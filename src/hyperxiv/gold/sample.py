"""Draw a deterministic random gold-set sample from arXiv papers."""

from pathlib import Path

import numpy as np
import pandas as pd

from hyperxiv.storage import write_csv, write_parquet

ANCHOR_CYCLE = "artificial_intelligence"
ANCHOR_YEAR = 2024

TARGET_TECHNOLOGIES: tuple[str, ...] = (
    "Embodied AI",
    "Multiagent Systems",
    "Artificial General Intelligence",
    "Prompt Engineering",
    "Edge AI",
    "Foundation Models",
    "Generative AI",
    "Cloud AI Services",
    "Autonomous Vehicles",
    "Computer Vision",
)

DEFAULT_CATEGORY = "cs.AI"
DEFAULT_START_YEAR = 2023
DEFAULT_END_YEAR = 2025
DEFAULT_SAMPLE_SIZE = 100
DEFAULT_SEED = 42

_REQUIRED_PAPER_COLUMNS = ("id", "date", "primary_category", "categories", "title", "abstract")
_REQUIRED_GARTNER_COLUMNS = ("cycle", "year", "canonical_technology", "phase_code", "position_rank")


def _has_category(categories: object, category: str) -> bool:
    if isinstance(categories, str):
        return category in categories.split()
    return category in categories


def filter_corpus(
    papers: pd.DataFrame,
    category: str = DEFAULT_CATEGORY,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    primary_only: bool = True,
) -> pd.DataFrame:
    """Filter arXiv papers to one category and inclusive year range."""
    missing = [col for col in _REQUIRED_PAPER_COLUMNS if col not in papers.columns]
    if missing:
        raise ValueError(f"Missing required paper columns: {missing}")
    if start_year > end_year:
        raise ValueError(f"start_year ({start_year}) must be <= end_year ({end_year})")

    dates = pd.to_datetime(papers["date"])
    years = dates.dt.year
    if primary_only:
        cat_mask = papers["primary_category"] == category
    else:
        cat_mask = papers["categories"].apply(lambda cs: _has_category(cs, category))

    filtered = papers.loc[cat_mask & years.between(start_year, end_year)].copy()
    if filtered.empty:
        raise ValueError(
            f"No papers found for category={category!r} (primary_only={primary_only}) "
            f"in {start_year}-{end_year}"
        )

    filtered["date"] = pd.to_datetime(filtered["date"])
    filtered["year"] = filtered["date"].dt.year.astype(int)
    return filtered.sort_values(["date", "id"], ignore_index=True)


def validate_target_technologies(
    gartner: pd.DataFrame,
    technologies: tuple[str, ...] = TARGET_TECHNOLOGIES,
    cycle: str = ANCHOR_CYCLE,
    year: int = ANCHOR_YEAR,
) -> tuple[str, ...]:
    """Verify all target technologies exist in the anchor Gartner chart and return them in curve order."""
    missing_cols = [col for col in _REQUIRED_GARTNER_COLUMNS if col not in gartner.columns]
    if missing_cols:
        raise ValueError(f"Missing required Gartner columns: {missing_cols}")
    if not technologies:
        raise ValueError("technologies must not be empty")
    if len(set(technologies)) != len(technologies):
        raise ValueError("technologies must not contain duplicates")

    chart = gartner[(gartner["cycle"] == cycle) & (gartner["year"] == year)]
    if chart.empty:
        raise ValueError(f"Gartner chart ({cycle!r}, {year}) not found")

    present = set(chart["canonical_technology"])
    unknown = [tech for tech in technologies if tech not in present]
    if unknown:
        raise ValueError(f"Technologies not found in ({cycle!r}, {year}): {unknown}")

    ordered = (
        chart[chart["canonical_technology"].isin(technologies)]
        .sort_values(["position_rank", "canonical_technology"])["canonical_technology"]
        .tolist()
    )
    return tuple(ordered)


def build_gold_sample(
    papers: pd.DataFrame,
    gartner: pd.DataFrame,
    *,
    n: int = DEFAULT_SAMPLE_SIZE,
    technologies: tuple[str, ...] = TARGET_TECHNOLOGIES,
    cycle: str = ANCHOR_CYCLE,
    anchor_year: int = ANCHOR_YEAR,
    category: str = DEFAULT_CATEGORY,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    primary_only: bool = True,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Draw `n` papers uniformly without replacement from the filtered arXiv slice."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    validate_target_technologies(gartner, technologies=technologies, cycle=cycle, year=anchor_year)
    corpus = filter_corpus(
        papers,
        category=category,
        start_year=start_year,
        end_year=end_year,
        primary_only=primary_only,
    )
    if len(corpus) < n:
        raise ValueError(f"Filtered corpus has {len(corpus)} papers, fewer than requested {n}")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(corpus), size=n, replace=False)
    sample = corpus.iloc[indices].reset_index(drop=True)
    sample.insert(0, "item_id", np.arange(1, len(sample) + 1, dtype=int))

    return sample.rename(columns={"id": "paper_id"})[
        ["item_id", "paper_id", "date", "year", "primary_category", "categories", "title", "abstract"]
    ]


def to_labeling_sheet(
    sample: pd.DataFrame,
    technologies: tuple[str, ...] = TARGET_TECHNOLOGIES,
) -> pd.DataFrame:
    """Build a blind annotation table with one label column per target technology."""
    sheet = pd.DataFrame(
        {
            "item_id": sample["item_id"],
            "title": sample["title"],
            "abstract": sample["abstract"],
        }
    )
    for tech in technologies:
        sheet[tech] = ""
    return sheet


def save_gold_sample(
    papers_path: Path,
    gartner_path: Path,
    sample_out: Path,
    sheet_out: Path,
    *,
    n: int = DEFAULT_SAMPLE_SIZE,
    category: str = DEFAULT_CATEGORY,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    primary_only: bool = True,
    seed: int = DEFAULT_SEED,
) -> int:
    """Draw the random gold-set sample and write both metadata Parquet and blind labeling CSV."""
    papers = pd.read_parquet(papers_path)
    gartner = pd.read_parquet(gartner_path)
    technologies = validate_target_technologies(gartner)
    sample = build_gold_sample(
        papers,
        gartner,
        n=n,
        technologies=technologies,
        category=category,
        start_year=start_year,
        end_year=end_year,
        primary_only=primary_only,
        seed=seed,
    )
    write_parquet(sample, sample_out)
    write_csv(to_labeling_sheet(sample, technologies=technologies), sheet_out)
    return len(sample)
