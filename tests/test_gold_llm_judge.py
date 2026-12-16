"""Tests for the LLM judge with a fake OpenAI-compatible client (no network)."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from typer.testing import CliRunner

from hyperxiv import config
from hyperxiv.cli import app
from hyperxiv.gold import llm_judge
from hyperxiv.gold.llm_judge import (
    RETRY_SEED_STEP,
    JudgeSettings,
    aggregate_runs,
    build_user_message,
    judge_paper,
    load_policy,
    parse_labels,
    read_run,
    run_seed,
    save_llm_judge,
)
from hyperxiv.gold.sample import TARGET_TECHNOLOGIES

TECHS = TARGET_TECHNOLOGIES


def _answer(label_for: dict[str, int] | None = None) -> str:
    label_for = label_for or {}
    return json.dumps({t: {"reason": f"evidence {label_for.get(t, 0)} for {t}", "label": label_for.get(t, 0)} for t in TECHS})


def _response(content: str | None, finish_reason: str = "stop") -> SimpleNamespace:
    message = SimpleNamespace(content=content, model_extra={"reasoning_content": "thinking"})
    return SimpleNamespace(
        id="resp-1",
        model="fake-model",
        choices=[SimpleNamespace(finish_reason=finish_reason, message=message)],
        usage=SimpleNamespace(prompt_tokens=900, completion_tokens=700, completion_tokens_details=None),
    )


class FakeClient:
    """Answers per call from `script(call_index, kwargs)`; thread-safe like the real client."""

    def __init__(self, script, models=("fake-model",)) -> None:
        self._script = script
        self._lock = threading.Lock()
        self.calls: list[dict] = []
        self.base_url = "http://fake/v1"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id=m, model_extra={"max_model_len": 131072}) for m in models])
        )

    def _create(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            index = len(self.calls) - 1
        return self._script(index, kwargs)


class OfflineClient:
    """Fails on any use: proves that complete runs are reused without the server."""

    def __getattr__(self, name):
        raise AssertionError(f"server used: {name}")


def _sheet(n: int = 4) -> pd.DataFrame:
    sheet = pd.DataFrame(
        {
            "item_id": [str(i) for i in range(1, n + 1)],
            "title": [f"Paper {i}" for i in range(1, n + 1)],
            "abstract": [f"Abstract with {{braces}} and\nline break {i}." for i in range(1, n + 1)],
        }
    )
    for tech in TECHS:
        sheet[tech] = ""
    return sheet


def _votes(_, kwargs) -> SimpleNamespace:
    """Item 2 / Generative AI gets labels 2, 1, 2 over the three runs; item 3 / Edge AI gets 0, 1, 1."""
    paper = kwargs["messages"][1]["content"]
    run = kwargs["seed"] - run_seed(1) + 1
    labels = {}
    if "Paper 2\n" in paper:
        labels["Generative AI"] = {1: 2, 2: 1, 3: 2}[run]
    if "Paper 3\n" in paper:
        labels["Edge AI"] = {1: 0, 2: 1, 3: 1}[run]
    return _response(_answer(labels))


class TestLlmJudge(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = load_policy(config.LABEL_POLICY)
        cls.settings = JudgeSettings(model="fake-model")
        cls.item = {"item_id": "7", "title": "A title", "abstract": "An abstract."}

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sheet_path = self.tmp / "sheet.csv"
        _sheet().to_csv(self.sheet_path, index=False)
        self.run_outs = tuple(self.tmp / "llm_judge" / f"run_{k}.json" for k in (1, 2, 3))
        self.labels_out = self.tmp / "labels.parquet"
        version = patch.object(llm_judge, "_fetch_vllm_version", return_value="0.0-test")
        version.start()
        self.addCleanup(version.stop)
        self.addCleanup(self._tmp.cleanup)

    def _save(self, client, **kwargs) -> int:
        return save_llm_judge(self.sheet_path, config.LABEL_POLICY, self.run_outs, self.labels_out, client, **kwargs)

    def test_policy_matches_target_technologies(self) -> None:
        self.assertEqual(set(self.policy.technologies), set(TECHS))
        self.assertTrue(self.policy.system_prompt.startswith("You are an expert annotator"))
        self.assertEqual(len(self.policy.sha256()), 64)

    def test_user_message_keeps_braces_and_lists_technologies(self) -> None:
        message = build_user_message(self.policy, "T", "uses {x}\n  and more", TECHS)
        self.assertIn("uses {x} and more", message)
        self.assertIn("\n".join(TECHS), message)
        self.assertNotIn("{title}", message)

    def test_parse_labels_validates(self) -> None:
        parsed = parse_labels(_answer({"Generative AI": 2}), TECHS)
        self.assertEqual(parsed["Generative AI"]["label"], 2)
        bad = json.loads(_answer())
        for broken in (
            None,
            "not json",
            json.dumps({k: v for k, v in bad.items() if k != "Edge AI"}),
            json.dumps({**bad, "Edge AI": {"reason": "x", "label": 3}}),
            json.dumps({**bad, "Edge AI": {"reason": "x", "label": True}}),
            json.dumps({**bad, "Edge AI": {"label": 1}}),
        ):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                parse_labels(broken, TECHS)

    def test_truncated_answer_is_retried_with_new_seed(self) -> None:
        def script(index, _):
            return _response(_answer()[:50], "length") if index == 0 else _response(_answer())

        client = FakeClient(script)
        record = judge_paper(client, self.settings, self.policy, self.item, TECHS)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["attempts"], 2)
        self.assertIn("finish_reason=length", record["errors"][0])

        first, retry = client.calls
        self.assertEqual((first["temperature"], first["top_p"]), (1.0, 1.0))
        self.assertEqual(first["reasoning_effort"], "medium")
        self.assertEqual(first["response_format"]["json_schema"]["schema"], self.policy.schema)
        self.assertEqual(retry["seed"] - first["seed"], RETRY_SEED_STEP)
        self.assertEqual(record["seed"], retry["seed"])

    def test_paper_fails_after_max_attempts(self) -> None:
        client = FakeClient(lambda *_: _response("{}"))
        record = judge_paper(client, self.settings, self.policy, self.item, TECHS, max_attempts=2)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(len(record["errors"]), 2)

    def test_three_runs_give_median_labels(self) -> None:
        client = FakeClient(_votes)
        self.assertEqual(self._save(client), 4)
        self.assertEqual(sorted({c["seed"] for c in client.calls}), [42, 43, 44])

        labels = pd.read_parquet(self.labels_out).set_index(["item_id", "technology"])
        self.assertEqual(len(labels), 4 * len(TECHS))
        genai = labels.loc[(2, "Generative AI")]
        self.assertEqual((genai["label"], genai["label_run_2"], genai["unanimous"]), (2, 1, False))
        self.assertEqual(genai["reason"], "evidence 2 for Generative AI")
        self.assertEqual(labels.loc[(3, "Edge AI"), "label"], 1)
        self.assertEqual(int(labels["unanimous"].sum()), 4 * len(TECHS) - 2)

        run = read_run(self.run_outs[1])
        self.assertEqual(run["run"]["settings"]["seed"], 43)
        self.assertEqual(run["run"]["server"]["vllm_version"], "0.0-test")
        self.assertEqual([r["item_id"] for r in run["records"]], [1, 2, 3, 4])

    def test_complete_runs_rebuild_labels_offline(self) -> None:
        self._save(FakeClient(_votes))
        self.labels_out.unlink()
        self.assertEqual(self._save(OfflineClient()), 4)
        self.assertTrue(self.labels_out.exists())

    def test_failed_run_blocks_labels_and_is_redone(self) -> None:
        def flaky(_, kwargs):
            if "Paper 3\n" in kwargs["messages"][1]["content"] and kwargs["seed"] % RETRY_SEED_STEP == run_seed(2):
                return _response("{}")
            return _votes(_, kwargs)

        with self.assertRaisesRegex(RuntimeError, r"\{2: \[3\]\}"):
            self._save(FakeClient(flaky))
        self.assertTrue(all(p.exists() for p in self.run_outs))
        self.assertFalse(self.labels_out.exists())

        retry = FakeClient(_votes)
        self.assertEqual(self._save(retry), 4)
        self.assertEqual({c["seed"] for c in retry.calls}, {run_seed(2)})

    def test_changed_prompt_requires_overwrite(self) -> None:
        self._save(FakeClient(_votes))
        run = read_run(self.run_outs[0])
        run["run"]["policy_sha256"] = "old"
        self.run_outs[0].write_text(json.dumps(run), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "--overwrite"):
            self._save(OfflineClient())
        self._save(FakeClient(_votes), overwrite=True)
        self.assertEqual(read_run(self.run_outs[0])["run"]["policy_sha256"], self.policy.sha256())

    def test_aggregate_needs_odd_run_count(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([])

    def test_cli_skip_and_overwrite(self) -> None:
        runner = CliRunner()
        with (
            patch.object(config, "GOLD_LABELING_SHEET", self.sheet_path),
            patch.object(config, "GOLD_LLM_JUDGE_RUNS", self.run_outs),
            patch.object(config, "GOLD_LLM_JUDGE_LABELS", self.labels_out),
            patch.object(llm_judge, "make_client", return_value=FakeClient(_votes)),
        ):
            built = runner.invoke(app, ["llm-judge", "--concurrency", "2"])
            self.assertEqual(built.exit_code, 0, built.output)
            self.assertIn("saved median LLM judge labels for 4 papers", built.output)

            skipped = runner.invoke(app, ["llm-judge"])
            self.assertEqual(skipped.exit_code, 0, skipped.output)
            self.assertIn("skip:", skipped.output)

            self.labels_out.unlink()
            rebuilt = runner.invoke(app, ["llm-judge"])
            self.assertEqual(rebuilt.exit_code, 0, rebuilt.output)
            self.assertIn("run 3: reuse", rebuilt.output)


if __name__ == "__main__":
    unittest.main()
