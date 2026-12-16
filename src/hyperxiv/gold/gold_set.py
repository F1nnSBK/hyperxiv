"""Final gold set: consolidated human labels, both annotators' labels, LLM judge labels and a val/test split."""

from pathlib import Path

import pandas as pd

from hyperxiv.gold.agreement import (
    PILOT_ITEMS,
    RESOLUTION_COLUMNS,
    normalize_text,
    agreement_table,
    load_human_labels,
    read_resolutions,
)
from hyperxiv.storage import write_parquet

SPLIT_SEED = 42
TEST_SIZE = 50  # papers; the other 50 (including the 10 pilot papers) are val


def consolidate(human: pd.DataFrame, resolutions: pd.DataFrame) -> pd.DataFrame:
    """Final human label per pair, following the label policy.

    - Both annotators agree: that label ("agreed").
    - They differ and `final` is filled in the disagreement sheet: that label ("discussed").
    - They differ and `final` is empty (no agreement reached): the lower label wins ("lower").
    """
    col_a, col_b = [c for c in human.columns if c.startswith("label_")]
    keys = ["item_id", "technology", col_a, col_b]
    differ = human[human[col_a] != human[col_b]].astype({"technology": str})[keys]
    sheet_keys = resolutions[keys] if set(keys) <= set(resolutions.columns) else pd.DataFrame(columns=keys)

    current = set(map(tuple, differ.itertuples(index=False)))
    listed = set(map(tuple, sheet_keys.itertuples(index=False)))
    if current != listed:
        missing, stale = sorted(current - listed)[:5], sorted(listed - current)[:5]
        raise ValueError(
            "Disagreement sheet does not match the annotators' current labels "
            f"(missing {missing}, stale {stale}); rebuild it with `uv run hyperxiv gold-agreement --overwrite`"
        )

    finals = resolutions.set_index(["item_id", "technology"])[list(RESOLUTION_COLUMNS)]
    invalid = finals[~finals["final"].str.strip().isin(["", "0", "1", "2"])]
    if not invalid.empty:
        raise ValueError(f"Invalid `final` values in the disagreement sheet: {invalid['final'].to_dict()}")

    out = human.copy()
    out["label"] = out[col_a]
    out["resolution"] = "agreed"
    out["note"] = ""
    for (item_id, tech), row in finals.iterrows():
        mask = (out["item_id"] == item_id) & (out["technology"].astype(str) == tech)
        final = row["final"].strip()
        if final:
            out.loc[mask, ["label", "resolution"]] = [int(final), "discussed"]
        else:
            out.loc[mask, ["label", "resolution"]] = [out.loc[mask, [col_a, col_b]].min(axis=1).iloc[0], "lower"]
        out.loc[mask, "note"] = row["note"]
    out["label"] = out["label"].astype("int8")
    return out


def split_papers(
    labels: pd.DataFrame, *, test_size: int = TEST_SIZE, seed: int = SPLIT_SEED, pilot: frozenset[int] = PILOT_ITEMS
) -> pd.Series:
    """val/test per paper. Pilot papers shaped the policy, so they always go to val; test is drawn from the rest,
    stratified by whether a paper is Core for any technology (Core labels are rare)."""
    from sklearn.model_selection import train_test_split

    has_core = labels.groupby("item_id")["label"].max().eq(2)
    candidates = has_core[~has_core.index.isin(pilot)]
    if len(candidates) <= test_size:
        raise ValueError(f"Only {len(candidates)} non-pilot papers, cannot draw {test_size} test papers")
    stratify = candidates.values if candidates.value_counts().min() >= 2 else None
    _, test_ids = train_test_split(
        candidates.index.to_numpy(), test_size=test_size, random_state=seed, stratify=stratify
    )
    split = pd.Series("val", index=has_core.index, name="split")
    split[split.index.isin(test_ids)] = "test"
    return split


def build_gold_set(
    human: pd.DataFrame, resolutions: pd.DataFrame, llm: pd.DataFrame, sample: pd.DataFrame
) -> pd.DataFrame:
    """Long table, one row per (paper, technology), sorted by item_id and sheet order."""
    final = consolidate(human, resolutions)

    llm_cols = [c for c in llm.columns if c.startswith("label_run_")]
    llm = llm.astype({"technology": str}).rename(
        columns={"label": "label_llm", "unanimous": "llm_unanimous", "reason": "llm_reason"}
        | {c: c.replace("label_run_", "label_llm_run_") for c in llm_cols}
    )
    final = final.assign(technology_key=final["technology"].astype(str))
    merged = final.merge(llm, left_on=["item_id", "technology_key"], right_on=["item_id", "technology"],
                         how="left", suffixes=("", "_llm")).drop(columns=["technology_key", "technology_llm"])
    if merged["label_llm"].isna().any():
        raise ValueError("LLM judge labels do not cover all papers; rebuild them with `uv run hyperxiv llm-judge`")

    papers = sample[["item_id", "paper_id", "date", "year", "primary_category", "title", "abstract"]]
    if set(papers["item_id"]) != set(merged["item_id"]):
        raise ValueError("gold_sample.parquet and the labels cover different item_ids")
    merged = merged.merge(papers, on="item_id")
    merged = merged.merge(split_papers(merged).reset_index(), on="item_id")
    merged["pilot"] = merged["item_id"].isin(PILOT_ITEMS)

    human_cols = [c for c in human.columns if c.startswith("label_")]
    llm_out = ["label_llm", *[c for c in merged.columns if c.startswith("label_llm_run_")], "llm_unanimous", "llm_reason"]
    columns = [
        "item_id", "paper_id", "split", "pilot", "technology", "label", "resolution", "note",
        *human_cols, *llm_out, "date", "year", "primary_category", "title", "abstract",
    ]  # fmt: skip
    gold = merged[columns].astype({"label_llm": "int8"})
    return gold.sort_values(["item_id", "technology"], ignore_index=True)


def save_gold_set(
    sheet_path: Path,
    annotation_paths: dict[str, Path],
    resolutions_path: Path,
    llm_labels_path: Path,
    sample_path: Path,
    out_path: Path,
) -> dict[str, object]:
    """Build and write the final gold set; returns counts and human-vs-LLM agreement (without pilot papers)."""
    human = load_human_labels(sheet_path, annotation_paths)
    sample = pd.read_parquet(sample_path)
    sheet_titles = pd.read_csv(sheet_path, usecols=["item_id", "title"]).set_index("item_id")["title"].map(normalize_text)
    sample_titles = sample.set_index("item_id")["title"].map(normalize_text)
    if not sheet_titles.sort_index().equals(sample_titles.sort_index()):
        raise ValueError("gold_sample.parquet does not match the labeling sheet (different snapshot?)")

    gold = build_gold_set(human, read_resolutions(resolutions_path), pd.read_parquet(llm_labels_path), sample)
    write_parquet(gold, out_path)

    papers = gold.drop_duplicates("item_id")
    return {
        "n_papers": len(papers),
        "split": papers["split"].value_counts().to_dict(),
        "resolution": gold["resolution"].value_counts().to_dict(),
        "human_vs_llm": agreement_table(gold, "label", "label_llm").loc["all"].to_dict(),
    }
