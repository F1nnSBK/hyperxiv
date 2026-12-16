"""Leak-free benchmark comparing Keyword, TF-IDF, EmbeddingGemma 2, and LLM judge on the frozen gold set."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hyperxiv.gold.agreement import agreement
from hyperxiv.storage import write_csv


def predict_exact_keyword(df: pd.DataFrame) -> np.ndarray:
    """Baseline using bare Gartner canonical technology strings (2 if in title, 1 if in abstract, else 0)."""
    patterns = {
        tech: re.compile(r"\b" + re.escape(str(tech).lower()) + r"\b")
        for tech in df["technology"].unique()
    }
    preds = np.zeros(len(df), dtype=np.int8)
    for idx, (title, abstract, tech) in enumerate(zip(df["title"], df["abstract"], df["technology"])):
        pat = patterns[tech]
        if pat.search(str(title).lower()):
            preds[idx] = 2
        elif pat.search(str(abstract).lower()):
            preds[idx] = 1
    return preds


def compute_tfidf_scores(df: pd.DataFrame, corpus_texts: list[str]) -> pd.Series:
    """Fit TF-IDF (1-3 grams) on unlabeled background texts and score each (paper, technology) pair."""
    if not corpus_texts:
        raise ValueError("corpus_texts must not be empty")
    techs = list(dict.fromkeys(df["technology"].astype(str)))
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, stop_words="english")
    vec.fit(corpus_texts)

    papers = df[["item_id", "title", "abstract"]].drop_duplicates("item_id").sort_values("item_id")
    paper_texts = (papers["title"].fillna("") + " " + papers["abstract"].fillna("")).tolist()
    sim_matrix = (vec.transform(paper_texts) @ vec.transform(techs).T).toarray()

    score_frame = pd.DataFrame(sim_matrix, columns=techs)
    score_frame["item_id"] = papers["item_id"].to_numpy()
    long_scores = score_frame.melt(id_vars=["item_id"], var_name="technology", value_name="tfidf_cos")
    merged = df[["item_id", "technology"]].astype({"technology": str}).merge(
        long_scores, on=["item_id", "technology"], how="left"
    )
    if merged["tfidf_cos"].isna().any():
        raise ValueError("Failed to compute TF-IDF scores for all (item_id, technology) pairs")
    return pd.Series(merged["tfidf_cos"].to_numpy(dtype=np.float64), index=df.index, name="tfidf_cos")


def attach_embedding_scores(
    df: pd.DataFrame,
    emb_scores_path: Path,
    bg_similarities_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach raw EmbeddingGemma 2 cosines and unsupervised per-technology z-scores (cs.AI 2023-2025 pool)."""
    if not emb_scores_path.exists():
        raise FileNotFoundError(f"Missing gold embedding scores: {emb_scores_path}")
    if not bg_similarities_path.exists():
        raise FileNotFoundError(f"Missing background similarities: {bg_similarities_path}")

    techs = list(dict.fromkeys(df["technology"].astype(str)))
    emb_wide = pd.read_parquet(emb_scores_path)
    missing_cols = [t for t in techs if t not in emb_wide.columns]
    if missing_cols:
        raise ValueError(f"Embedding scores missing technologies: {missing_cols}")

    if bg_similarities_path.suffix.lower() == ".csv":
        bg_stats = pd.read_csv(bg_similarities_path)[["technology", "bg_mean", "bg_std"]].copy()
        missing_bg = set(techs) - set(bg_stats["technology"])
        if missing_bg:
            raise ValueError(f"Background stats CSV missing technologies: {sorted(missing_bg)}")
    else:
        bg_all = pd.read_parquet(bg_similarities_path)
        bg_pool = bg_all[(bg_all["primary_category"] == "cs.AI") & (bg_all["year"].between(2023, 2025))]
        if bg_pool.empty:
            raise ValueError("Background cs.AI 2023-2025 pool is empty")
        bg_stats = pd.DataFrame(
            {
                "technology": techs,
                "bg_mean": [float(bg_pool[t].mean()) for t in techs],
                "bg_std": [float(bg_pool[t].std()) for t in techs],
            }
        )
    if (bg_stats["bg_std"] <= 0).any():
        raise ValueError("Zero variance encountered in background embedding similarities")

    emb_z_wide = emb_wide[["item_id", *techs]].copy()
    mean_map = dict(zip(bg_stats["technology"], bg_stats["bg_mean"]))
    std_map = dict(zip(bg_stats["technology"], bg_stats["bg_std"]))
    for t in techs:
        emb_z_wide[t] = (emb_z_wide[t] - mean_map[t]) / std_map[t]

    raw_long = emb_wide.melt(id_vars=["item_id"], value_vars=techs, var_name="technology", value_name="emb_cos")
    z_long = emb_z_wide.melt(id_vars=["item_id"], value_vars=techs, var_name="technology", value_name="emb_z")

    out = df.copy()
    out["technology_key"] = out["technology"].astype(str)
    out = (
        out.merge(raw_long, left_on=["item_id", "technology_key"], right_on=["item_id", "technology"], how="left", suffixes=("", "_r"))
        .drop(columns=["technology_r"])
        .merge(z_long, left_on=["item_id", "technology_key"], right_on=["item_id", "technology"], how="left", suffixes=("", "_z"))
        .drop(columns=["technology_z", "technology_key"])
    )
    if out["emb_cos"].isna().any() or out["emb_z"].isna().any():
        raise ValueError("Missing EmbeddingGemma 2 scores after merge with gold set")
    return out, bg_stats


def tune_ordinal_thresholds(val_scores: np.ndarray, val_labels: np.ndarray, *, n_grid: int = 120) -> dict[str, float]:
    """Grid-search ordered thresholds t1 <= t2 on validation data maximizing linear weighted kappa."""
    scores = np.asarray(val_scores, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=int)
    if len(scores) != len(labels) or len(scores) == 0:
        raise ValueError("val_scores and val_labels must be non-empty and of equal length")

    unique_vals = np.unique(scores)
    if len(unique_vals) <= n_grid:
        grid = unique_vals
    else:
        grid = np.unique(np.quantile(scores, np.linspace(0.05, 0.995, n_grid)))
    best_kappa = -2.0
    best_t1 = float(grid[0])
    best_t2 = float(grid[0])

    for i, t1 in enumerate(grid):
        for t2 in grid[i:]:
            pred = np.where(scores >= t2, 2, np.where(scores >= t1, 1, 0))
            if len(np.unique(np.concatenate([labels, pred]))) < 2:
                continue
            k = float(cohen_kappa_score(labels, pred, weights="linear"))
            if k > best_kappa:
                best_kappa = k
                best_t1 = float(t1)
                best_t2 = float(t2)

    return {"t1": best_t1, "t2": best_t2, "val_kappa_linear": best_kappa}


def apply_ordinal_thresholds(scores: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """Map continuous scores to ordinal labels 0/1/2 using t1 <= t2."""
    s = np.asarray(scores, dtype=np.float64)
    return np.where(s >= t2, 2, np.where(s >= t1, 1, 0)).astype(np.int8)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute ordinal agreement, Core/Any F1, and optional threshold-free ROC-AUC/PR-AUC."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    ag = agreement(yt, yp)
    out = {
        "n": int(len(yt)),
        "raw_agreement": ag["raw_agreement"],
        "kappa": ag["kappa"],
        "kappa_linear": ag["kappa_linear"],
        "kappa_core": ag["kappa_core"],
        "core_precision": float(precision_score(yt == 2, yp == 2, zero_division=0)),
        "core_recall": float(recall_score(yt == 2, yp == 2, zero_division=0)),
        "core_f1": float(f1_score(yt == 2, yp == 2, zero_division=0)),
        "any_f1": float(f1_score(yt >= 1, yp >= 1, zero_division=0)),
        "pred_core": int((yp == 2).sum()),
        "pred_mention": int((yp == 1).sum()),
        "roc_auc_core": float("nan"),
        "pr_auc_core": float("nan"),
        "roc_auc_any": float("nan"),
        "pr_auc_any": float("nan"),
    }
    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        if len(np.unique(yt == 2)) == 2:
            out["roc_auc_core"] = float(roc_auc_score(yt == 2, sc))
            out["pr_auc_core"] = float(average_precision_score(yt == 2, sc))
        if len(np.unique(yt >= 1)) == 2:
            out["roc_auc_any"] = float(roc_auc_score(yt >= 1, sc))
            out["pr_auc_any"] = float(average_precision_score(yt >= 1, sc))
    return out


def mcnemar_pairwise(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    core_only: bool = False,
) -> dict[str, float | int]:
    """Exact two-sided binomial McNemar test comparing two classifiers on paired test items."""
    yt = np.asarray(y_true, dtype=int)
    pa = np.asarray(pred_a, dtype=int)
    pb = np.asarray(pred_b, dtype=int)
    if core_only:
        ok_a = (pa == 2) == (yt == 2)
        ok_b = (pb == 2) == (yt == 2)
    else:
        ok_a = pa == yt
        ok_b = pb == yt

    a_only = int(np.sum(ok_a & ~ok_b))
    b_only = int(np.sum(~ok_a & ok_b))
    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else float(binomtest(min(a_only, b_only), discordant, 0.5).pvalue)
    return {
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": discordant,
        "p_value": p_value,
    }


def per_technology_ranking(test_df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Threshold-free ROC-AUC and PR-AUC per technology on held-out test pairs."""
    rows = []
    for tech, group in test_df.groupby("technology", observed=True, sort=False):
        y_any = (group["label"] >= 1).to_numpy()
        y_core = (group["label"] == 2).to_numpy()
        sc = group[score_col].to_numpy(dtype=np.float64)
        n_pos = int(y_any.sum())
        n_core = int(y_core.sum())
        rows.append(
            {
                "technology": str(tech),
                "n_pos_any": n_pos,
                "n_core": n_core,
                "roc_auc_any": float(roc_auc_score(y_any, sc)) if 0 < n_pos < len(y_any) else float("nan"),
                "pr_auc_any": float(average_precision_score(y_any, sc)) if n_pos > 0 else float("nan"),
                "roc_auc_core": float(roc_auc_score(y_core, sc)) if 0 < n_core < len(y_core) else float("nan"),
                "median_pos": float(np.median(sc[y_any])) if n_pos > 0 else float("nan"),
                "median_neg": float(np.median(sc[~y_any])) if n_pos < len(y_any) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def run_benchmark(
    gold_set_path: Path,
    arxiv_papers_path: Path,
    emb_scores_path: Path,
    bg_similarities_path: Path,
    *,
    out_summary_csv: Path | None = None,
    out_mcnemar_csv: Path | None = None,
) -> dict[str, object]:
    """Run the full leak-free comparison (val tuning, test evaluation, McNemar tests, per-tech ranking)."""
    gold = pd.read_parquet(gold_set_path)
    papers = pd.read_parquet(arxiv_papers_path, columns=["date", "primary_category", "title", "abstract"])
    pool = papers[(papers["primary_category"] == "cs.AI") & (papers["date"].dt.year.between(2023, 2025))]
    pool_texts = (pool["title"].fillna("") + " " + pool["abstract"].fillna("")).tolist()

    df, bg_stats = attach_embedding_scores(gold, emb_scores_path, bg_similarities_path)
    df["pred_exact"] = predict_exact_keyword(df)
    df["tfidf_cos"] = compute_tfidf_scores(df, pool_texts)

    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()
    if set(val["item_id"]) & set(test["item_id"]):
        raise ValueError("Data leakage detected: overlapping item_ids between val and test")

    thresholds = {
        "tfidf": tune_ordinal_thresholds(val["tfidf_cos"].to_numpy(), val["label"].to_numpy()),
        "emb_raw": tune_ordinal_thresholds(val["emb_cos"].to_numpy(), val["label"].to_numpy()),
        "emb_z": tune_ordinal_thresholds(val["emb_z"].to_numpy(), val["label"].to_numpy()),
    }

    test["pred_tfidf"] = apply_ordinal_thresholds(test["tfidf_cos"], thresholds["tfidf"]["t1"], thresholds["tfidf"]["t2"])
    test["pred_emb_raw"] = apply_ordinal_thresholds(test["emb_cos"], thresholds["emb_raw"]["t1"], thresholds["emb_raw"]["t2"])
    test["pred_emb_z"] = apply_ordinal_thresholds(test["emb_z"], thresholds["emb_z"]["t1"], thresholds["emb_z"]["t2"])

    methods = [
        ("1. Exact Keyword", "pred_exact", None),
        ("2. TF-IDF", "pred_tfidf", "tfidf_cos"),
        ("3. EmbeddingGemma 2 (raw)", "pred_emb_raw", "emb_cos"),
        ("4. EmbeddingGemma 2 (z-norm)", "pred_emb_z", "emb_z"),
        ("5. LLM Judge (gpt-oss-120b)", "label_llm", None),
    ]

    y_test = test["label"].to_numpy()
    summary_rows = []
    for label, pred_col, score_col in methods:
        sc = test[score_col].to_numpy() if score_col else None
        summary_rows.append({"method": label, **evaluate_predictions(y_test, test[pred_col].to_numpy(), scores=sc)})
    if {"label_darian", "label_finn"} <= set(test.columns):
        summary_rows.append(
            {
                "method": "Ref. Human (Darian vs. Finn)",
                **evaluate_predictions(test["label_darian"].to_numpy(), test["label_finn"].to_numpy()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    mcnemar_rows = []
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            name_a, col_a, _ = methods[i]
            name_b, col_b, _ = methods[j]
            for task_name, core_only in (("ordinal_012", False), ("core_binary", True)):
                res = mcnemar_pairwise(y_test, test[col_a].to_numpy(), test[col_b].to_numpy(), core_only=core_only)
                mcnemar_rows.append({"task": task_name, "method_a": name_a, "method_b": name_b, **res})
    mcnemar_df = pd.DataFrame(mcnemar_rows)

    per_tech_df = per_technology_ranking(test, "emb_cos")

    if out_summary_csv is not None:
        write_csv(summary_df, out_summary_csv)
    if out_mcnemar_csv is not None:
        write_csv(mcnemar_df, out_mcnemar_csv)

    return {
        "summary": summary_df,
        "mcnemar": mcnemar_df,
        "per_technology": per_tech_df,
        "bg_stats": bg_stats,
        "thresholds": thresholds,
        "test": test,
        "val": val,
    }


def error_breakdown_by_method(test_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Core misses, Core false positives (from Unrelated vs. Mention), and Any errors per method."""
    method_cols = [
        ("Exact Keyword", "pred_exact"),
        ("TF-IDF", "pred_tfidf"),
        ("Embedding (raw)", "pred_emb_raw"),
        ("Embedding (z-norm)", "pred_emb_z"),
        ("LLM Judge", "label_llm"),
    ]
    y = test_df["label"].to_numpy()
    rows = []
    for name, col in method_cols:
        p = test_df[col].to_numpy()
        rows.append(
            {
                "method": name,
                "exact_errors": int((p != y).sum()),
                "core_fn": int(((y == 2) & (p < 2)).sum()),
                "core_fp_from_0": int(((y == 0) & (p == 2)).sum()),
                "core_fp_from_1": int(((y == 1) & (p == 2)).sum()),
                "any_fp": int(((y == 0) & (p >= 1)).sum()),
                "any_fn": int(((y >= 1) & (p == 0)).sum()),
            }
        )
    return pd.DataFrame(rows)


def contradiction_summary(test_df: pd.DataFrame) -> pd.DataFrame:
    """Measure model accuracy under human disagreement and internal LLM run disagreement."""
    df = test_df.copy()
    df["human_agreed"] = df["label_darian"] == df["label_finn"]
    rows = []
    for label, mask in [
        ("Humans agreed (pre-consensus)", df["human_agreed"]),
        ("Humans disagreed (pre-consensus)", ~df["human_agreed"]),
        ("LLM 3 runs unanimous", df["llm_unanimous"]),
        ("LLM 3 runs split", ~df["llm_unanimous"]),
    ]:
        part = df[mask]
        rows.append(
            {
                "subset": label,
                "n_pairs": int(len(part)),
                "llm_exact_acc": float((part["label_llm"] == part["label"]).mean()) if len(part) else float("nan"),
                "emb_raw_exact_acc": float((part["pred_emb_raw"] == part["label"]).mean()) if len(part) else float("nan"),
                "tfidf_exact_acc": float((part["pred_tfidf"] == part["label"]).mean()) if len(part) else float("nan"),
                "llm_core_fp_rate": float(((part["label"] < 2) & (part["label_llm"] == 2)).mean()) if len(part) else float("nan"),
            }
        )
    return pd.DataFrame(rows)
