"""Paper counts per category and year from the arXiv metadata snapshot."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from hyperxiv.storage import write_parquet


def year_from_id(arxiv_id: str) -> int:
    """Submission year encoded in the id: `YYMM.NNNNN` or old style `archive/YYMMNNN`."""
    yy = int(arxiv_id.rsplit("/", 1)[-1][:2])
    # arXiv started in 1991, so 91-99 belong to the 1900s.
    return 1900 + yy if yy >= 91 else 2000 + yy


def count_snapshot(snapshot: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream the snapshot once and count papers.

    Returns:
        category_year: one row per (category, year) with `n_any` (category listed
            at all) and `n_primary` (category listed first).
        years: one row per year with `n_total`, `n_cs_any`, `n_cs_primary`.
    """
    any_counts: Counter[tuple[str, int]] = Counter()
    primary_counts: Counter[tuple[str, int]] = Counter()
    total: Counter[int] = Counter()
    cs_any: Counter[int] = Counter()
    cs_primary: Counter[int] = Counter()

    with snapshot.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            year = year_from_id(record["id"])
            categories = record["categories"].split()

            total[year] += 1
            primary_counts[(categories[0], year)] += 1
            for category in set(categories):
                any_counts[(category, year)] += 1
            if any(c.startswith("cs.") for c in categories):
                cs_any[year] += 1
            if categories[0].startswith("cs."):
                cs_primary[year] += 1

    category_year = pd.DataFrame(
        [
            (category, year, n, primary_counts[(category, year)])
            for (category, year), n in any_counts.items()
        ],
        columns=["category", "year", "n_any", "n_primary"],
    ).sort_values(["category", "year"], ignore_index=True)

    years = (
        pd.DataFrame({"n_total": total, "n_cs_any": cs_any, "n_cs_primary": cs_primary})
        .fillna(0)
        .astype(int)
        .rename_axis("year")
        .sort_index()
        .reset_index()
    )
    return category_year, years


def save_snapshot_stats(snapshot: Path, category_year_out: Path, years_out: Path) -> None:
    """Count the snapshot and write both tables as Parquet."""
    category_year, years = count_snapshot(snapshot)
    for df, out in ((category_year, category_year_out), (years, years_out)):
        write_parquet(df, out)
