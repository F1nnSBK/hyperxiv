"""Tests for annotator agreement, consolidation and the final gold set."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from hyperxiv import config
from hyperxiv.cli import app
from hyperxiv.gold.agreement import (
    PILOT_ITEMS,
    agreement,
    agreement_table,
    load_human_labels,
    read_resolutions,
    save_disagreements,
)
from hyperxiv.gold.gold_set import TEST_SIZE, consolidate, save_gold_set, split_papers
from hyperxiv.gold.sample import TARGET_TECHNOLOGIES

TECHS = list(TARGET_TECHNOLOGIES)
N = 100


def _sheet() -> pd.DataFrame:
    sheet = pd.DataFrame(
        {"item_id": range(1, N + 1), "title": [f"Paper {i}" for i in range(1, N + 1)], "abstract": "Text."}
    )
    for tech in TECHS:
        sheet[tech] = ""
    return sheet


def _labels(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice([0, 1, 2], size=(N, len(TECHS)), p=[0.85, 0.08, 0.07])


def _export(sheet: pd.DataFrame, labels: np.ndarray, path: Path) -> None:
    out = sheet.copy()
    out[TECHS] = labels.astype(str)
    out.to_csv(path, index=False)


class TestGoldAgreement(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.sheet = _sheet()
        self.sheet_path = self.tmp / "sheet.csv"
        self.sheet.to_csv(self.sheet_path, index=False)

        self.darian = _labels()
        self.finn = self.darian.copy()
        self.finn[[20, 30, 40], 0] = (self.finn[[20, 30, 40], 0] + 1) % 3  # 3 disagreements outside the pilot
        self.finn[0, 1] = (self.finn[0, 1] + 1) % 3  # 1 disagreement in the pilot
        self.paths = {"darian": self.tmp / "darian.csv", "finn": self.tmp / "finn.csv"}
        _export(self.sheet, self.darian, self.paths["darian"])
        _export(self.sheet, self.finn, self.paths["finn"])
        self.disagreements = self.tmp / "disagreements.csv"

    def test_blank_counts_as_zero_but_unlabeled_paper_fails(self) -> None:
        sheet = self.sheet.copy()
        sheet[TECHS] = "0"
        sheet.loc[0, TECHS[0]] = ""
        sheet.to_csv(self.paths["darian"], index=False)
        labels = load_human_labels(self.sheet_path, self.paths)
        self.assertEqual(labels.loc[0, "label_darian"], 0)

        sheet.loc[1, TECHS] = ""
        sheet.to_csv(self.paths["darian"], index=False)
        with self.assertRaisesRegex(ValueError, r"without any label.*\[2\]"):
            load_human_labels(self.sheet_path, self.paths)

        sheet.loc[1, TECHS] = "3"
        sheet.to_csv(self.paths["darian"], index=False)
        with self.assertRaisesRegex(ValueError, "invalid labels"):
            load_human_labels(self.sheet_path, self.paths)

    def test_agreement_excludes_pilot(self) -> None:
        self.assertEqual(agreement([0, 1, 2], [0, 1, 2])["kappa"], 1.0)
        self.assertTrue(math.isnan(agreement([0, 0], [0, 0])["kappa"]))

        labels = load_human_labels(self.sheet_path, self.paths)
        table = agreement_table(labels, "label_darian", "label_finn")
        self.assertEqual(table.loc["all", "n"], (N - len(PILOT_ITEMS)) * len(TECHS))
        self.assertEqual(round(table.loc["all", "raw_agreement"] * table.loc["all", "n"]), 900 - 3)

    def test_rebuilt_disagreement_sheet_keeps_resolutions(self) -> None:
        summary = save_disagreements(self.sheet_path, self.paths, self.disagreements)
        self.assertEqual((summary["n_disagreements"], summary["n_pilot_disagreements"]), (4, 1))

        sheet = read_resolutions(self.disagreements)
        sheet.loc[sheet["item_id"] == 21, ["final", "note"]] = ["2", "agreed after talk"]
        sheet.to_csv(self.disagreements, index=False)

        self.assertEqual(save_disagreements(self.sheet_path, self.paths, self.disagreements)["n_resolved"], 1)
        kept = read_resolutions(self.disagreements).set_index("item_id")
        self.assertEqual((kept.at[21, "final"], kept.at[21, "note"]), ("2", "agreed after talk"))

    def test_consolidate_follows_policy(self) -> None:
        save_disagreements(self.sheet_path, self.paths, self.disagreements)
        sheet = read_resolutions(self.disagreements)
        sheet.loc[sheet["item_id"] == 21, "final"] = "2"
        final = consolidate(load_human_labels(self.sheet_path, self.paths), sheet).set_index(["item_id", "technology"])

        self.assertEqual(final.at[(21, TECHS[0]), "label"], 2)
        self.assertEqual(final.at[(21, TECHS[0]), "resolution"], "discussed")
        lower = final.loc[(31, TECHS[0])]
        self.assertEqual((lower["resolution"], lower["label"]), ("lower", min(self.darian[30, 0], self.finn[30, 0])))
        self.assertEqual((final["resolution"] == "agreed").sum(), N * len(TECHS) - 4)

        self.finn[50, 3] = (self.finn[50, 3] + 1) % 3  # new disagreement after the sheet was built
        _export(self.sheet, self.finn, self.paths["finn"])
        with self.assertRaisesRegex(ValueError, "gold-agreement --overwrite"):
            consolidate(load_human_labels(self.sheet_path, self.paths), sheet)

    def test_split_keeps_pilot_in_val(self) -> None:
        labels = pd.DataFrame({"item_id": np.repeat(range(1, N + 1), 2), "label": _labels()[:, :2].ravel()})
        split = split_papers(labels)
        self.assertEqual((split == "test").sum(), TEST_SIZE)
        self.assertTrue((split[list(PILOT_ITEMS)] == "val").all())
        pd.testing.assert_series_equal(split, split_papers(labels))

    def test_cli_waits_then_builds_gold_set(self) -> None:
        llm = load_human_labels(self.sheet_path, self.paths).rename(columns={"label_darian": "label"})
        llm = llm.drop(columns="label_finn").assign(
            label_run_1=lambda d: d["label"], label_run_2=lambda d: d["label"], label_run_3=lambda d: d["label"],
            unanimous=True, reason="r",
        )
        llm_path = self.tmp / "llm.parquet"
        llm.to_parquet(llm_path, index=False)
        sample = self.sheet[["item_id", "title", "abstract"]].assign(
            paper_id=lambda d: "2401." + d["item_id"].astype(str), date=pd.Timestamp("2024-01-01"), year=2024,
            primary_category="cs.AI",
        )
        sample_path = self.tmp / "sample.parquet"
        sample.to_parquet(sample_path, index=False)
        gold_path = self.tmp / "processed" / "gold_set.parquet"

        runner = CliRunner()
        missing = {"darian": self.paths["darian"], "finn": self.tmp / "nope.csv"}
        with patch.object(config, "GOLD_ANNOTATIONS", missing):
            waiting = runner.invoke(app, ["gold-agreement"])
            self.assertEqual(waiting.exit_code, 0, waiting.output)
            self.assertIn("wait:", waiting.output)

        with (
            patch.object(config, "GOLD_LABELING_SHEET", self.sheet_path),
            patch.object(config, "GOLD_ANNOTATIONS", self.paths),
            patch.object(config, "GOLD_DISAGREEMENTS", self.disagreements),
            patch.object(config, "GOLD_LLM_JUDGE_LABELS", llm_path),
            patch.object(config, "GOLD_SAMPLE", sample_path),
            patch.object(config, "GOLD_SET", gold_path),
        ):
            built = runner.invoke(app, ["gold-agreement"])
            self.assertEqual(built.exit_code, 0, built.output)
            self.assertIn("saved 4 disagreements", built.output)

            gold = runner.invoke(app, ["gold-set"])
            self.assertEqual(gold.exit_code, 0, gold.output)
            self.assertIn("took the lower label", gold.output)

        gold = pd.read_parquet(gold_path)
        self.assertEqual(len(gold), N * len(TECHS))
        self.assertEqual(gold.drop_duplicates("item_id")["split"].value_counts().to_dict(), {"val": 50, "test": 50})
        for col in ("label", "label_darian", "label_finn", "label_llm", "label_llm_run_3", "paper_id", "pilot"):
            self.assertIn(col, gold.columns)

        direct = save_gold_set(self.sheet_path, self.paths, self.disagreements, llm_path, sample_path, gold_path)
        self.assertEqual(direct["n_papers"], N)


if __name__ == "__main__":
    unittest.main()
