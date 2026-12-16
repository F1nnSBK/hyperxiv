"""LLM-as-a-judge: label the gold set with an OpenAI-compatible (vLLM) server.

Prompt, user message and JSON schema are read from `LABEL_POLICY.md`, so the policy
stays the single source of truth and the judge cannot silently drift from it.

The judge runs several times with sampling (temperature 1, as recommended for gpt-oss).
Each run is stored as raw JSON; the final label per (paper, technology) is the median
over the runs (self-consistency on an ordinal scale).
"""

import hashlib
import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from hyperxiv.storage import write_parquet, write_text

# Request settings, see LABEL_POLICY.md ("Request settings").
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0
DEFAULT_SEED = 42  # run k uses DEFAULT_SEED + k - 1
RETRY_SEED_STEP = 1000  # attempt a uses run seed + (a - 1) * RETRY_SEED_STEP, so a retry samples anew
# Reasoning tokens count against max_tokens, so the limit must cover reasoning plus ~600 tokens of JSON.
DEFAULT_MAX_TOKENS = 8192
DEFAULT_CONCURRENCY = 16
DEFAULT_TIMEOUT_S = 900.0
DEFAULT_MAX_ATTEMPTS = 3

REASONING_EFFORTS = ("low", "medium", "high")
LABELS = (0, 1, 2)
BASE_COLUMNS = ("item_id", "title", "abstract")
SCHEMA_NAME = "gold_labels"

Progress = Callable[[int, int, int, dict[str, Any]], None]  # (run, done, total, record)
Log = Callable[[str], None]


@dataclass(frozen=True)
class Policy:
    """Prompt parts taken verbatim from LABEL_POLICY.md."""

    system_prompt: str
    user_template: str
    schema: dict[str, Any]

    @property
    def technologies(self) -> tuple[str, ...]:
        return tuple(self.schema["required"])

    def sha256(self) -> str:
        """Fingerprint of everything the model sees besides the paper, to prove the prompt stayed frozen."""
        payload = json.dumps(
            [self.system_prompt, self.user_template, self.schema], sort_keys=True, ensure_ascii=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class JudgeSettings:
    """Sampling and length settings sent with every request of one run."""

    model: str
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    seed: int = DEFAULT_SEED
    max_tokens: int = DEFAULT_MAX_TOKENS

    def __post_init__(self) -> None:
        if self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}, got {self.reasoning_effort!r}")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")


def run_seed(run: int, base_seed: int = DEFAULT_SEED) -> int:
    """Seed of run k (1-based). Runs need different seeds, or sampling would repeat the same answers."""
    return base_seed + run - 1


def _section(text: str, heading: str) -> str:
    start = text.find(f"\n{heading}\n")
    if start == -1:
        raise ValueError(f"Heading {heading!r} not found in label policy")
    end = text.find("\n#", start + len(heading) + 2)
    return text[start : end if end != -1 else len(text)]


def _fenced_block(text: str, heading: str, language: str) -> str:
    match = re.search(rf"```{language}\n(.*?)\n```", _section(text, heading), re.DOTALL)
    if not match:
        raise ValueError(f"No ```{language} block below {heading!r} in label policy")
    return match.group(1)


def load_policy(policy_path: Path) -> Policy:
    """Read system prompt, user message template and JSON schema from LABEL_POLICY.md."""
    text = policy_path.read_text(encoding="utf-8")
    policy = Policy(
        system_prompt=_fenced_block(text, "### System prompt", "text"),
        user_template=_fenced_block(text, "### User message", "text"),
        schema=json.loads(_fenced_block(text, "### JSON schema", "json")),
    )
    for placeholder in ("{title}", "{abstract}", "{technologies}"):
        if placeholder not in policy.user_template:
            raise ValueError(f"User message template lacks {placeholder}")
    if set(policy.schema.get("properties", {})) != set(policy.schema.get("required", [])):
        raise ValueError("JSON schema: properties and required technologies differ")
    return policy


def _clean(text: str) -> str:
    # arXiv abstracts contain hard line breaks; the HTML labeler shows them collapsed, so the model sees the same.
    return " ".join(str(text).split())


def build_user_message(policy: Policy, title: str, abstract: str, technologies: tuple[str, ...]) -> str:
    """Fill the user message template. Plain replace, so braces in abstracts are kept as they are."""
    return (
        policy.user_template.replace("{title}", _clean(title))
        .replace("{abstract}", _clean(abstract))
        .replace("{technologies}", "\n".join(technologies))
    )


def parse_labels(content: str | None, technologies: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Parse and validate the model's JSON answer. Raises ValueError on any deviation from the schema."""
    if not content:
        raise ValueError("empty response content")
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("response is not a JSON object")
    if set(data) != set(technologies):
        missing = sorted(set(technologies) - set(data))
        extra = sorted(set(data) - set(technologies))
        raise ValueError(f"technology keys differ (missing={missing}, extra={extra})")

    parsed: dict[str, dict[str, Any]] = {}
    for tech in technologies:
        entry = data[tech]
        if not isinstance(entry, dict):
            raise ValueError(f"{tech}: entry is not an object")
        label = entry.get("label")
        reason = entry.get("reason")
        # bool is a subclass of int in Python, so exclude it explicitly.
        if isinstance(label, bool) or label not in LABELS:
            raise ValueError(f"{tech}: invalid label {label!r}")
        if not isinstance(reason, str):
            raise ValueError(f"{tech}: reason is not a string")
        parsed[tech] = {"label": int(label), "reason": reason.strip()}
    return parsed


def _extra(obj: Any, *names: str) -> Any:
    """Read a field vLLM adds beyond the OpenAI schema (e.g. reasoning_content)."""
    extra = getattr(obj, "model_extra", None) or {}
    for name in names:
        value = extra.get(name, getattr(obj, name, None))
        if value is not None:
            return value
    return None


def _usage(response: Any) -> dict[str, int | None]:
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
    }


def judge_paper(
    client: Any,
    settings: JudgeSettings,
    policy: Policy,
    item: dict[str, str],
    technologies: tuple[str, ...],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any]:
    """Label one paper. Truncated or invalid answers are retried with a new seed, never repaired."""
    from openai import APIError

    messages = [
        {"role": "system", "content": policy.system_prompt},
        {"role": "user", "content": build_user_message(policy, item["title"], item["abstract"], technologies)},
    ]
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": SCHEMA_NAME, "schema": policy.schema, "strict": True},
    }

    errors: list[str] = []
    record: dict[str, Any] = {"item_id": int(item["item_id"])}
    for attempt in range(1, max_attempts + 1):
        seed = settings.seed + (attempt - 1) * RETRY_SEED_STEP
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=settings.model,
                messages=messages,
                temperature=settings.temperature,
                top_p=settings.top_p,
                seed=seed,
                n=1,
                max_tokens=settings.max_tokens,
                reasoning_effort=settings.reasoning_effort,
                response_format=response_format,
            )
        except APIError as exc:
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            continue
        latency = time.perf_counter() - started

        choice = response.choices[0]
        record.update(
            {
                "attempts": attempt,
                "seed": seed,
                "response_id": getattr(response, "id", None),
                "model": getattr(response, "model", None),
                "finish_reason": choice.finish_reason,
                "content": choice.message.content,
                "reasoning": _extra(choice.message, "reasoning_content", "reasoning"),
                "latency_s": round(latency, 3),
                **_usage(response),
            }
        )
        if choice.finish_reason != "stop":
            errors.append(f"attempt {attempt}: finish_reason={choice.finish_reason}")
            continue
        try:
            record["labels"] = parse_labels(choice.message.content, technologies)
        except ValueError as exc:
            errors.append(f"attempt {attempt}: {exc}")
            continue
        return {**record, "status": "ok", "errors": errors}

    return {**record, "attempts": max_attempts, "status": "failed", "errors": errors}


def run_judge(
    client: Any,
    settings: JudgeSettings,
    policy: Policy,
    sheet: pd.DataFrame,
    *,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Label every paper of the sheet in parallel; returns one record per paper, sorted by item_id."""
    if concurrency <= 0:
        raise ValueError(f"concurrency must be positive, got {concurrency}")
    technologies = tuple(sheet.columns[len(BASE_COLUMNS) :])
    items = sheet[list(BASE_COLUMNS)].to_dict("records")

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(judge_paper, client, settings, policy, item, technologies, max_attempts=max_attempts)
            for item in items
        ]
        for future in as_completed(futures):
            records.append(future.result())
            if progress:
                progress(len(records), len(items), records[-1])
    return sorted(records, key=lambda r: r["item_id"])


def make_client(base_url: str, api_key: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> Any:
    """OpenAI client pointed at the vLLM server. Connection errors are retried by the client itself."""
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=2)


def resolve_model(client: Any, model: str | None) -> str:
    """Use the given model, or the only model the server offers."""
    if model:
        return model
    available = [m.id for m in client.models.list().data]
    if len(available) != 1:
        raise ValueError(f"Server offers {len(available)} models, choose one with --model: {available}")
    return available[0]


def _fetch_vllm_version(base_url: str) -> str | None:
    # vLLM serves /version next to /v1, not below it.
    import httpx

    root = str(base_url).rstrip("/").removesuffix("/v1")
    try:
        response = httpx.get(f"{root}/version", timeout=10)
        response.raise_for_status()
        return response.json().get("version")
    except (httpx.HTTPError, ValueError):
        return None


def server_info(client: Any, model: str) -> dict[str, Any]:
    """Model card fields vLLM reports, plus the vLLM version, for the run record."""
    card = next((m for m in client.models.list().data if m.id == model), None)
    return {
        "base_url": str(getattr(client, "base_url", "")),
        "vllm_version": _fetch_vllm_version(getattr(client, "base_url", "")),
        "model_id": model,
        "model_root": _extra(card, "root") if card else None,
        "max_model_len": _extra(card, "max_model_len") if card else None,
    }


def sheet_fingerprint(sheet_path: Path) -> str:
    """SHA-256 of the sheet's content, independent of line endings and a UTF-8 BOM.

    Git on Windows may check the LF file out with CRLF (core.autocrlf), and pandas writes CRLF
    on Windows, so hashing raw bytes would flag an unchanged sheet as changed.
    """
    content = sheet_path.read_bytes().removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def load_sheet(sheet_path: Path) -> pd.DataFrame:
    """Read the blind labeling sheet as strings and check its header."""
    sheet = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    if tuple(sheet.columns[: len(BASE_COLUMNS)]) != BASE_COLUMNS:
        raise ValueError(f"Sheet must start with columns {BASE_COLUMNS}, got {list(sheet.columns[:3])}")
    if sheet["item_id"].duplicated().any():
        raise ValueError("Sheet contains duplicate item_id values")
    return sheet


def save_judge_run(
    sheet: pd.DataFrame,
    policy: Policy,
    run_out: Path,
    client: Any,
    settings: JudgeSettings,
    *,
    run: int,
    sheet_sha256: str,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    progress: Progress | None = None,
) -> list[int]:
    """Run the judge once over the sheet and write the raw run as JSON. Returns failed item_ids."""
    technologies = tuple(sheet.columns[len(BASE_COLUMNS) :])
    started_at = datetime.now(UTC)
    records = run_judge(
        client,
        settings,
        policy,
        sheet,
        concurrency=concurrency,
        max_attempts=max_attempts,
        progress=(lambda done, total, record: progress(run, done, total, record)) if progress else None,
    )
    finished_at = datetime.now(UTC)

    failed = [r["item_id"] for r in records if r["status"] != "ok"]
    meta = {
        "run": run,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "wall_time_s": round((finished_at - started_at).total_seconds(), 1),
        "settings": asdict(settings),
        "retry_seed_step": RETRY_SEED_STEP,
        "concurrency": concurrency,
        "max_attempts": max_attempts,
        "server": server_info(client, settings.model),
        "policy_sha256": policy.sha256(),
        "sheet_sha256": sheet_sha256,
        "technologies": list(technologies),
        "n_items": len(records),
        "n_failed": len(failed),
        "failed_item_ids": failed,
    }
    write_text(json.dumps({"run": meta, "records": records}, ensure_ascii=False, indent=2) + "\n", run_out)
    return failed


def read_run(run_path: Path) -> dict[str, Any]:
    return json.loads(run_path.read_text(encoding="utf-8"))


def _stale_reason(run: dict[str, Any], policy: Policy, sheet_sha256: str) -> str | None:
    """Why an existing run no longer matches the current prompt and sheet, or None if it does."""
    meta = run["run"]
    if meta["policy_sha256"] != policy.sha256():
        return "prompt or schema in LABEL_POLICY.md changed since this run"
    if meta["sheet_sha256"] != sheet_sha256:
        return "labeling sheet changed since this run"
    return None


def _comparable(settings: dict[str, Any]) -> dict[str, Any]:
    # Runs differ only in their seed.
    return {k: v for k, v in settings.items() if k != "seed"}


def aggregate_runs(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Long table, one row per (paper, technology): median label over runs plus every run's label.

    The reason is taken from the first run whose label equals the median.
    """
    if not runs or len(runs) % 2 == 0:
        raise ValueError(f"Need an odd number of runs for a median label, got {len(runs)}")
    technologies = runs[0]["run"]["technologies"]
    settings = [_comparable(r["run"]["settings"]) for r in runs]
    if any(s != settings[0] for s in settings):
        raise ValueError("Runs used different settings (besides the seed); rerun with --overwrite")
    if len({r["run"]["policy_sha256"] for r in runs}) != 1:
        raise ValueError("Runs used different prompts; rerun with --overwrite")

    by_run = [{rec["item_id"]: rec for rec in r["records"] if rec["status"] == "ok"} for r in runs]
    item_ids = sorted(by_run[0])
    if any(sorted(b) != item_ids for b in by_run):
        raise ValueError("Runs cover different papers; rerun with --overwrite")

    rows = []
    for item_id in item_ids:
        for tech in technologies:
            per_run = [b[item_id]["labels"][tech] for b in by_run]
            labels = [entry["label"] for entry in per_run]
            median = sorted(labels)[len(labels) // 2]
            row = {
                "item_id": item_id,
                "technology": tech,
                "label": median,
                **{f"label_run_{k}": label for k, label in enumerate(labels, start=1)},
                "unanimous": len(set(labels)) == 1,
                "reason": next(entry["reason"] for entry in per_run if entry["label"] == median),
            }
            rows.append(row)

    table = pd.DataFrame(rows)
    for col in ["label", *(f"label_run_{k}" for k in range(1, len(runs) + 1))]:
        table[col] = table[col].astype("int8")
    table["item_id"] = table["item_id"].astype("int64")
    table["technology"] = pd.Categorical(table["technology"], categories=technologies, ordered=True)
    return table.sort_values(["item_id", "technology"], ignore_index=True)


def save_llm_judge(
    sheet_path: Path,
    policy_path: Path,
    run_outs: tuple[Path, ...],
    labels_out: Path,
    client: Any,
    *,
    model: str | None = None,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    overwrite: bool = False,
    progress: Progress | None = None,
    log: Log | None = None,
) -> int:
    """Make sure all runs (one raw JSON per path in `run_outs`) exist and are complete, then write the median labels.

    Existing complete runs are reused (no server needed), so a fresh clone rebuilds the labels
    offline from the run files in Git. Runs with failed papers are redone. A run made with a
    different prompt or sheet is an error unless `overwrite` is set, which redoes every run.
    Returns the number of labeled papers.
    """
    if not run_outs or len(run_outs) % 2 == 0:
        raise ValueError(f"Need a positive odd number of runs (median label), got {len(run_outs)}")
    log = log or (lambda _: None)
    sheet = load_sheet(sheet_path)
    technologies = tuple(sheet.columns[len(BASE_COLUMNS) :])
    policy = load_policy(policy_path)
    if set(policy.technologies) != set(technologies):
        raise ValueError(
            f"Policy schema and sheet disagree on technologies: {sorted(set(policy.technologies) ^ set(technologies))}"
        )
    sheet_sha256 = sheet_fingerprint(sheet_path)

    settings: JudgeSettings | None = None
    failed_runs: dict[int, list[int]] = {}
    for run, path in enumerate(run_outs, start=1):
        if path.exists() and not overwrite:
            existing = read_run(path)
            if stale := _stale_reason(existing, policy, sheet_sha256):
                raise ValueError(f"run {run} ({path}): {stale}; rerun all runs with --overwrite")
            if not existing["run"]["n_failed"]:
                log(f"run {run}: reuse {path}")
                continue
            log(f"run {run}: redo ({existing['run']['n_failed']} failed papers)")

        if settings is None:
            settings = JudgeSettings(
                model=resolve_model(client, model), reasoning_effort=reasoning_effort, max_tokens=max_tokens
            )
        log(f"run {run}: {settings.model}, seed {run_seed(run)}")
        failed = save_judge_run(
            sheet,
            policy,
            path,
            client,
            replace(settings, seed=run_seed(run)),
            run=run,
            sheet_sha256=sheet_sha256,
            concurrency=concurrency,
            max_attempts=max_attempts,
            progress=progress,
        )
        if failed:
            failed_runs[run] = failed

    if failed_runs:
        raise RuntimeError(f"Failed papers per run, labels not written (rerun to redo these runs): {failed_runs}")
    labels = aggregate_runs([read_run(p) for p in run_outs])
    write_parquet(labels, labels_out)
    return labels["item_id"].nunique()
