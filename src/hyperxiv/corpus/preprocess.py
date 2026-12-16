"""Filter the arXiv snapshot to selected categories and store the papers as Parquet."""

import json
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

from hyperxiv.storage import write_parquet

DEFAULT_PREFIXES = ("cs.",)


def clean_text(text: str) -> str:
    """Collapse whitespace; titles and abstracts are hard-wrapped in the snapshot."""
    return " ".join(text.split())


def load_papers(snapshot: Path, prefixes: tuple[str, ...] = DEFAULT_PREFIXES) -> pd.DataFrame:
    """Papers with at least one category starting with one of `prefixes`.

    Columns: id, date (v1 submission), primary_category (first listed),
    categories (list), title, abstract.
    """
    rows = []
    with snapshot.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            categories = record["categories"].split()
            if not any(c.startswith(prefixes) for c in categories):
                continue
            rows.append(
                {
                    "id": record["id"],
                    "date": parsedate_to_datetime(record["versions"][0]["created"]).date(),
                    "primary_category": categories[0],
                    "categories": categories,
                    "title": clean_text(record["title"]),
                    "abstract": clean_text(record["abstract"]),
                }
            )

    papers = pd.DataFrame(rows)
    papers["date"] = pd.to_datetime(papers["date"])
    return papers.sort_values(["date", "id"], ignore_index=True)


def save_papers(snapshot: Path, out: Path, prefixes: tuple[str, ...] = DEFAULT_PREFIXES) -> int:
    """Filter the snapshot, write it as Parquet and return the number of papers."""
    papers = load_papers(snapshot, prefixes)
    write_parquet(papers, out)
    return len(papers)
