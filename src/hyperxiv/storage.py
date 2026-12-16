"""Writing pipeline outputs."""

from pathlib import Path

import pandas as pd


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write via a temp file and rename.

    Pipeline steps skip existing outputs, so an interrupted write must never
    leave a partial file at the final path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def write_text(text: str, path: Path) -> None:
    """Write a UTF-8 text file atomically via a temp file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    # newline="\n": same bytes on Windows and Linux.
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV file atomically via a temp file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    # lineterminator="\n": same bytes on Windows and Linux (pandas uses os.linesep otherwise).
    df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(path)
