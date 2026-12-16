from pathlib import Path
from typing import Annotated

import typer

from hyperxiv import config

app = typer.Typer(no_args_is_help=True)

Overwrite = Annotated[bool, typer.Option("--overwrite", help="Rebuild outputs even if they exist.")]
Prefix = Annotated[
    list[str] | None,
    typer.Option(help="Category prefix to keep, repeatable. Default: cs."),
]


def _skip(*outputs: Path, overwrite: bool) -> bool:
    """True if all outputs exist and the step should not run again."""
    if overwrite or not all(p.exists() for p in outputs):
        return False
    for p in outputs:
        typer.echo(f"skip: {p} exists (use --overwrite to rebuild)")
    return True


@app.callback()
def main() -> None:
    pass


@app.command()
def paths() -> None:
    """Show configured paths and check whether they exist."""
    for path in (config.DATA_DIR, config.ARXIV_SNAPSHOT, config.GARTNER_RAW, config.GARTNER_ALIASES):
        status = "ok" if path.exists() else "missing"
        typer.echo(f"{status:<8} {path}")


@app.command()
def snapshot_stats(overwrite: Overwrite = False) -> None:
    """Count arXiv papers per category and year and save them as Parquet."""
    outputs = (config.ARXIV_CATEGORY_YEAR_COUNTS, config.ARXIV_YEAR_COUNTS)
    if _skip(*outputs, overwrite=overwrite):
        return
    from hyperxiv.corpus.stats import save_snapshot_stats

    save_snapshot_stats(config.ARXIV_SNAPSHOT, *outputs)

    for p in outputs:
        typer.echo(f"saved {p}")


@app.command()
def preprocess(prefix: Prefix = None, overwrite: Overwrite = False) -> None:
    """Filter the arXiv snapshot by category and save the papers as Parquet."""
    if _skip(config.ARXIV_PAPERS, overwrite=overwrite):
        return
    from hyperxiv.corpus.preprocess import DEFAULT_PREFIXES, save_papers

    n = save_papers(config.ARXIV_SNAPSHOT, config.ARXIV_PAPERS, tuple(prefix or DEFAULT_PREFIXES))

    typer.echo(f"saved {n} papers to {config.ARXIV_PAPERS}")


@app.command()
def gartner(overwrite: Overwrite = False) -> None:
    """Validate the curated Gartner Hype Cycle dataset and save it as Parquet."""
    if _skip(config.GARTNER_HYPE_CYCLES, overwrite=overwrite):
        return
    from hyperxiv.gartner.preprocess import save_hype_cycles

    n = save_hype_cycles(config.GARTNER_RAW, config.GARTNER_ALIASES, config.GARTNER_HYPE_CYCLES)

    typer.echo(f"saved {n} Gartner entries to {config.GARTNER_HYPE_CYCLES}")


@app.command()
def gold_sample(
    n: Annotated[int | None, typer.Option(help="Number of random papers to draw. Default: 100.")] = None,
    category: Annotated[str | None, typer.Option(help="arXiv category to filter on. Default: cs.AI.")] = None,
    start_year: Annotated[int | None, typer.Option(help="First submission year (inclusive). Default: 2023.")] = None,
    end_year: Annotated[int | None, typer.Option(help="Last submission year (inclusive). Default: 2025.")] = None,
    primary_only: Annotated[
        bool,
        typer.Option("--primary-only/--include-cross-listed", help="Match primary category only or any listed category."),
    ] = True,
    seed: Annotated[int | None, typer.Option(help="Random seed for deterministic sampling. Default: 42.")] = None,
    overwrite: Overwrite = False,
) -> None:
    """Draw a deterministic random sample of arXiv papers and a blind labeling CSV."""
    outputs = (config.GOLD_SAMPLE, config.GOLD_LABELING_SHEET)
    if _skip(*outputs, overwrite=overwrite):
        return
    from hyperxiv.gold.sample import (
        DEFAULT_CATEGORY,
        DEFAULT_END_YEAR,
        DEFAULT_SAMPLE_SIZE,
        DEFAULT_SEED,
        DEFAULT_START_YEAR,
        save_gold_sample,
    )

    count = save_gold_sample(
        config.ARXIV_PAPERS,
        config.GARTNER_HYPE_CYCLES,
        config.GOLD_SAMPLE,
        config.GOLD_LABELING_SHEET,
        n=DEFAULT_SAMPLE_SIZE if n is None else n,
        category=DEFAULT_CATEGORY if category is None else category,
        start_year=DEFAULT_START_YEAR if start_year is None else start_year,
        end_year=DEFAULT_END_YEAR if end_year is None else end_year,
        primary_only=primary_only,
        seed=DEFAULT_SEED if seed is None else seed,
    )

    typer.echo(f"saved {count} gold-set papers to {config.GOLD_SAMPLE} and {config.GOLD_LABELING_SHEET}")


@app.command()
def llm_judge(
    model: Annotated[
        str | None, typer.Option(help="Model id on the server. Default: $HYPERXIV_LLM_MODEL or the server's only model.")
    ] = None,
    base_url: Annotated[str | None, typer.Option(help="OpenAI-compatible base URL. Default: config.LLM_BASE_URL.")] = None,
    reasoning_effort: Annotated[str | None, typer.Option(help="low, medium or high. Default: medium.")] = None,
    max_tokens: Annotated[int | None, typer.Option(help="Token limit per answer, reasoning included. Default: 8192.")] = None,
    concurrency: Annotated[int | None, typer.Option(help="Parallel requests to the server. Default: 16.")] = None,
    overwrite: Overwrite = False,
) -> None:
    """Label the gold sheet with the LLM judge (3 runs, median label; prompt and schema from LABEL_POLICY.md).

    Complete runs in outputs/llm_judge/ are reused, so without --overwrite the labels rebuild offline.
    """
    outputs = (*config.GOLD_LLM_JUDGE_RUNS, config.GOLD_LLM_JUDGE_LABELS)
    if _skip(*outputs, overwrite=overwrite):
        return
    from hyperxiv.gold.llm_judge import (
        DEFAULT_CONCURRENCY,
        DEFAULT_MAX_TOKENS,
        DEFAULT_REASONING_EFFORT,
        make_client,
        save_llm_judge,
    )

    def progress(run: int, done: int, total: int, record: dict) -> None:
        latency = record.get("latency_s", "-")
        typer.echo(f"run {run} [{done:>3}/{total}] item {record['item_id']:>3} {record['status']} ({latency} s)")

    client = make_client(base_url or config.LLM_BASE_URL, config.LLM_API_KEY)
    count = save_llm_judge(
        config.GOLD_LABELING_SHEET,
        config.LABEL_POLICY,
        config.GOLD_LLM_JUDGE_RUNS,
        config.GOLD_LLM_JUDGE_LABELS,
        client,
        model=model or config.LLM_MODEL,
        reasoning_effort=reasoning_effort or DEFAULT_REASONING_EFFORT,
        max_tokens=DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
        concurrency=DEFAULT_CONCURRENCY if concurrency is None else concurrency,
        overwrite=overwrite,
        progress=progress,
        log=typer.echo,
    )

    typer.echo(f"saved median LLM judge labels for {count} papers to {config.GOLD_LLM_JUDGE_LABELS}")


def _missing(*inputs: Path) -> bool:
    """True if a hand-made input does not exist yet; the step then waits instead of failing."""
    missing = [p for p in inputs if not p.exists()]
    for p in missing:
        typer.echo(f"wait: {p} missing")
    return bool(missing)


def _fmt(value: float) -> str:
    return "n/a" if value != value else f"{value:.3f}"  # NaN check


@app.command()
def gold_agreement(overwrite: Overwrite = False) -> None:
    """Compare both annotators (Cohen's kappa without the 10 pilot papers) and write the disagreement sheet.

    --overwrite rebuilds the sheet after a re-export; filled-in `final` and `note` values are kept.
    """
    if _missing(*config.GOLD_ANNOTATIONS.values()):
        typer.echo("export your labels from the labeler into outputs/tables/ first (see README.md)")
        return
    if _skip(config.GOLD_DISAGREEMENTS, overwrite=overwrite):
        return
    from hyperxiv.gold.agreement import save_disagreements

    s = save_disagreements(config.GOLD_LABELING_SHEET, config.GOLD_ANNOTATIONS, config.GOLD_DISAGREEMENTS)

    typer.echo(
        f"items 11-100 ({s['n']} pairs): raw agreement {_fmt(s['raw_agreement'])}, kappa {_fmt(s['kappa'])}, "
        f"linear weighted kappa {_fmt(s['kappa_linear'])}, Core-vs-rest kappa {_fmt(s['kappa_core'])}"
    )
    typer.echo(
        f"saved {s['n_disagreements']} disagreements ({s['n_pilot_disagreements']} in pilot papers, "
        f"{s['n_resolved']} resolved) to {config.GOLD_DISAGREEMENTS}"
    )


@app.command()
def gold_set(overwrite: Overwrite = False) -> None:
    """Build the final gold set: consolidated label, both annotators, LLM judge and a 50/50 val/test split."""
    if _missing(*config.GOLD_ANNOTATIONS.values(), config.GOLD_DISAGREEMENTS):
        typer.echo("run `uv run hyperxiv gold-agreement` once both label files are in outputs/tables/")
        return
    if _skip(config.GOLD_SET, overwrite=overwrite):
        return
    from hyperxiv.gold.gold_set import save_gold_set

    s = save_gold_set(
        config.GOLD_LABELING_SHEET,
        config.GOLD_ANNOTATIONS,
        config.GOLD_DISAGREEMENTS,
        config.GOLD_LLM_JUDGE_LABELS,
        config.GOLD_SAMPLE,
        config.GOLD_SET,
    )

    h = s["human_vs_llm"]
    typer.echo(f"split {s['split']}, resolution {s['resolution']}")
    if s["resolution"].get("lower"):
        typer.echo(f"note: {s['resolution']['lower']} pairs without a `final` value took the lower label")
    typer.echo(
        f"human vs. LLM, items 11-100 ({h['n']} pairs): raw agreement {_fmt(h['raw_agreement'])}, "
        f"kappa {_fmt(h['kappa'])}, linear weighted kappa {_fmt(h['kappa_linear'])}"
    )
    typer.echo(f"saved gold set ({s['n_papers']} papers) to {config.GOLD_SET}")


@app.command()
def run(prefix: Prefix = None, overwrite: Overwrite = False) -> None:
    """Run the full pipeline once, step by step. Steps with existing outputs are skipped."""
    steps = [
        ("gartner", lambda: gartner(overwrite)),
        ("snapshot-stats", lambda: snapshot_stats(overwrite)),
        ("preprocess", lambda: preprocess(prefix, overwrite)),
        ("gold-sample", lambda: gold_sample(overwrite=overwrite)),
        ("llm-judge", lambda: llm_judge(overwrite=overwrite)),
        ("gold-agreement", lambda: gold_agreement(overwrite)),
        ("gold-set", lambda: gold_set(overwrite)),
    ]
    for i, (name, step) in enumerate(steps, start=1):
        typer.echo(f"[{i}/{len(steps)}] {name}")
        step()
