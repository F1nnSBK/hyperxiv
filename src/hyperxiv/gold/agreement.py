"""Agreement between gold-set annotators and the disagreement sheet for consolidation.

Each annotator exports a CSV from the HTML labeler (same columns as the blind labeling sheet).
Agreement is measured without the pilot papers: the annotators discussed them together to
settle the label policy, so their labels are not independent.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from hyperxiv.gold.llm_judge import BASE_COLUMNS, load_sheet
from hyperxiv.storage import write_csv

PILOT_ITEMS = frozenset(range(1, 11))  # items 1-10: discussed together to calibrate the label policy
LABELS = (0, 1, 2)
VALID_CELLS = ("", "0", "1", "2")
RESOLUTION_COLUMNS = ("final", "note")


def normalize_text(text: object) -> str:
    return " ".join(str(text).split())


def technologies_of(sheet: pd.DataFrame) -> tuple[str, ...]:
    return tuple(sheet.columns[len(BASE_COLUMNS) :])


def load_annotations(path: Path, sheet: pd.DataFrame) -> pd.Series:
    """Read one annotator's labeler export; returns labels indexed by (item_id, technology).

    A blank cell counts as 0 (label policy), but a paper with only blank cells was not labeled
    at all, which is an error.
    """
    ann = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(ann.columns) != list(sheet.columns):
        raise ValueError(f"{path.name}: columns differ from the labeling sheet")
    if sorted(ann["item_id"].astype(int)) != sorted(sheet["item_id"].astype(int)):
        raise ValueError(f"{path.name}: item_ids differ from the labeling sheet")

    ann = ann.assign(item_id=ann["item_id"].astype(int)).set_index("item_id").sort_index()
    titles = sheet.assign(item_id=sheet["item_id"].astype(int)).set_index("item_id").sort_index()["title"]
    changed = [i for i in ann.index if normalize_text(ann.at[i, "title"]) != normalize_text(titles[i])]
    if changed:
        raise ValueError(f"{path.name}: titles differ from the labeling sheet for item_ids {changed}")

    techs = list(technologies_of(sheet))
    cells = ann[techs].apply(lambda col: col.str.strip())
    stacked = cells.stack()
    invalid = stacked[~stacked.isin(VALID_CELLS)]
    if not invalid.empty:
        raise ValueError(f"{path.name}: invalid labels {invalid.to_dict()}; expected 0, 1, 2 or blank")
    unlabeled = cells.index[(cells == "").all(axis=1)].tolist()
    if unlabeled:
        raise ValueError(f"{path.name}: papers without any label (not labeled yet?): {unlabeled}")

    labels = cells.replace("", "0").astype("int8").stack()
    labels.index.names = ["item_id", "technology"]
    return labels


def load_human_labels(sheet_path: Path, annotation_paths: dict[str, Path]) -> pd.DataFrame:
    """Long table item_id, technology, label_<annotator> for exactly two annotators, in sheet order."""
    if len(annotation_paths) != 2:
        raise ValueError(f"Expected two annotators, got {list(annotation_paths)}")
    sheet = load_sheet(sheet_path)
    techs = technologies_of(sheet)
    table = pd.concat(
        {f"label_{name}": load_annotations(path, sheet) for name, path in annotation_paths.items()}, axis=1
    ).reset_index()
    table["technology"] = pd.Categorical(table["technology"], categories=techs, ordered=True)
    return table.sort_values(["item_id", "technology"], ignore_index=True)


def _kappa(a: np.ndarray, b: np.ndarray, **kwargs) -> float:
    from sklearn.metrics import cohen_kappa_score

    # Undefined if both raters use one and the same label throughout (expected agreement = 1).
    if len(np.unique(np.concatenate([a, b]))) < 2:
        return float("nan")
    return float(cohen_kappa_score(a, b, **kwargs))


def agreement(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Raw agreement and Cohen's kappa on the 0/1/2 scale, plus kappa for Core vs. not Core."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    return {
        "n": len(a),
        "raw_agreement": float((a == b).mean()) if len(a) else float("nan"),
        "kappa": _kappa(a, b),
        "kappa_linear": _kappa(a, b, weights="linear"),
        "kappa_core": _kappa(a == 2, b == 2),
        "core_a": int((a == 2).sum()),
        "core_b": int((b == 2).sum()),
    }


def agreement_table(
    labels: pd.DataFrame, col_a: str, col_b: str, *, exclude: frozenset[int] = PILOT_ITEMS
) -> pd.DataFrame:
    """Agreement over all paper-technology pairs ("all") and per technology, without the excluded items."""
    data = labels[~labels["item_id"].isin(exclude)]
    rows = [{"technology": "all", **agreement(data[col_a], data[col_b])}]
    for tech, group in data.groupby("technology", observed=True, sort=True):
        rows.append({"technology": tech, **agreement(group[col_a], group[col_b])})
    return pd.DataFrame(rows).set_index("technology")


def find_disagreements(human: pd.DataFrame, sheet: pd.DataFrame) -> pd.DataFrame:
    """One row per paper-technology pair where the two annotators differ, with empty resolution columns."""
    col_a, col_b = [c for c in human.columns if c.startswith("label_")]
    titles = sheet.assign(item_id=sheet["item_id"].astype(int))[["item_id", "title"]]
    rows = human[human[col_a] != human[col_b]].merge(titles, on="item_id")
    rows["title"] = rows["title"].map(normalize_text)
    rows = rows[["item_id", "technology", "title", col_a, col_b]].astype({"technology": str})
    for col in RESOLUTION_COLUMNS:
        rows[col] = ""
    return rows.reset_index(drop=True)


def read_resolutions(path: Path) -> pd.DataFrame:
    """Read the (hand-edited) disagreement sheet."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in table.columns:
        if col == "item_id" or col.startswith("label_"):
            table[col] = table[col].astype(int)
    return table


def keep_resolutions(new: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Carry filled-in `final` and `note` over to a rebuilt sheet, if both annotators' labels are unchanged."""
    keys = ["item_id", "technology", *[c for c in new.columns if c.startswith("label_")]]
    if not set(keys) <= set(existing.columns):
        return new
    carried = existing[[*keys, *RESOLUTION_COLUMNS]]
    merged = new.drop(columns=list(RESOLUTION_COLUMNS)).merge(carried, on=keys, how="left")
    return merged.fillna({col: "" for col in RESOLUTION_COLUMNS})


def save_disagreements(sheet_path: Path, annotation_paths: dict[str, Path], out_path: Path) -> dict[str, object]:
    """Write the disagreement sheet (keeping filled resolutions) and return the agreement summary."""
    human = load_human_labels(sheet_path, annotation_paths)
    sheet = load_sheet(sheet_path)
    rows = find_disagreements(human, sheet)
    if out_path.exists():
        rows = keep_resolutions(rows, read_resolutions(out_path))
    write_csv(rows, out_path)

    col_a, col_b = (f"label_{name}" for name in annotation_paths)
    overall = agreement_table(human, col_a, col_b).loc["all"].to_dict()
    in_pilot = rows["item_id"].isin(PILOT_ITEMS)
    return {
        **overall,
        "n_disagreements": len(rows),
        "n_pilot_disagreements": int(in_pilot.sum()),
        "n_resolved": int((rows["final"] != "").sum()),
    }
