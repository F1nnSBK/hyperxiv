"""Lead/lag and event-study analysis linking arXiv research trajectories to Gartner Hype Cycles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import shapiro, spearmanr, ttest_1samp, wilcoxon

from hyperxiv.storage import write_csv

REQUIRED_YEARLY_COLS = frozenset(
    {"scope", "year", "n_papers_year", "canonical_technology", "mean_cosine", "n_ge_74", "n_ge_76", "n_ge_78"}
)
REQUIRED_GARTNER_COLS = frozenset({"canonical_technology", "year", "phase_code", "phase_order"})


def prepare_yearly_series(
    yearly_df: pd.DataFrame,
    *,
    scope: str = "all_cs",
    year_min: int = 2008,
    year_max: int = 2025,
) -> pd.DataFrame:
    """Filter yearly similarity aggregates to one scope/window and compute corpus-normalized shares and cross-sectional year z-scores."""
    missing = REQUIRED_YEARLY_COLS - set(yearly_df.columns)
    if missing:
        raise ValueError(f"yearly_df missing required columns: {sorted(missing)}")

    df = yearly_df[(yearly_df["scope"] == scope) & (yearly_df["year"].between(year_min, year_max))].copy()
    if df.empty:
        raise ValueError(f"No rows found for scope={scope!r} in years {year_min}..{year_max}")
    if (df["n_papers_year"] <= 0).any():
        raise ValueError("n_papers_year must be strictly positive")

    for thresh in (70, 72, 74, 76, 78, 80, 82):
        col = f"n_ge_{thresh}"
        if col in df.columns:
            df[f"share_{thresh}"] = df[col] / df["n_papers_year"]

    # Cross-sectional z-score within each year removes corpus-wide AI drift across all 530 technologies.
    for metric in [c for c in ("mean_cosine", "share_74", "share_76", "share_78", "share_80") if c in df.columns]:
        df[f"{metric}_xs_z"] = df.groupby("year")[metric].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
        )
    return df.sort_values(["canonical_technology", "year"], ignore_index=True)


def extract_gartner_first_entries(
    gartner_df: pd.DataFrame,
    *,
    entry_year_min: int = 2012,
    entry_year_max: int = 2021,
) -> pd.DataFrame:
    """First year each canonical technology ever appears on any Gartner Hype Cycle within a symmetric window."""
    missing = REQUIRED_GARTNER_COLS - set(gartner_df.columns)
    if missing:
        raise ValueError(f"gartner_df missing required columns: {sorted(missing)}")

    first = (
        gartner_df.groupby("canonical_technology", as_index=False)["year"]
        .min()
        .rename(columns={"year": "event_year"})
    )
    return first[first["event_year"].between(entry_year_min, entry_year_max)].sort_values(
        ["event_year", "canonical_technology"], ignore_index=True
    )


def extract_gartner_peaks(
    gartner_df: pd.DataFrame,
    *,
    peak_year_min: int = 2012,
    peak_year_max: int = 2021,
) -> pd.DataFrame:
    """First Gartner Peak of Inflated Expectations (PK) year per canonical technology within a symmetric observation window."""
    missing = REQUIRED_GARTNER_COLS - set(gartner_df.columns)
    if missing:
        raise ValueError(f"gartner_df missing required columns: {sorted(missing)}")

    pk = (
        gartner_df[gartner_df["phase_code"] == "PK"]
        .groupby("canonical_technology", as_index=False)["year"]
        .min()
        .rename(columns={"year": "gartner_peak_year"})
    )
    pk = pk[pk["gartner_peak_year"].between(peak_year_min, peak_year_max)].sort_values(
        ["gartner_peak_year", "canonical_technology"], ignore_index=True
    )
    return pk


def compute_entry_event_study(
    yearly_series: pd.DataFrame,
    gartner_entries: pd.DataFrame,
    *,
    window_radius: int = 4,
    pre_hit_threshold: int = 10,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Event study aligned to first Gartner appearance (rel_year = 0), plus pre-entry activity and before/after Wilcoxon tests."""
    event_col = "event_year" if "event_year" in gartner_entries.columns else "gartner_first_year"
    merged = yearly_series.merge(gartner_entries, on="canonical_technology", how="inner")
    merged["rel_year"] = merged["year"] - merged[event_col]
    win = merged[merged["rel_year"].between(-window_radius, window_radius)].copy()

    expected_len = 2 * window_radius + 1
    complete = win.groupby("canonical_technology")["rel_year"].nunique()
    win = win[win["canonical_technology"].isin(complete[complete == expected_len].index)].copy()
    if win.empty:
        raise ValueError("No technologies have complete coverage over the entry event-study window")

    win["detrend_cos"] = win.groupby("canonical_technology")["mean_cosine_xs_z"].transform(lambda s: s - s.mean())
    win["raw_s76_z"] = win.groupby("canonical_technology")["share_76"].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
    )

    def _se(s: pd.Series) -> float:
        return float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0

    es = (
        win.groupby("rel_year", as_index=False)
        .agg(
            n_technologies=("canonical_technology", "nunique"),
            raw_s76_pct=("share_76", lambda s: float(s.mean() * 100.0)),
            raw_s76_z_mean=("raw_s76_z", "mean"),
            raw_s76_z_se=("raw_s76_z", _se),
            detrend_cos_mean=("detrend_cos", "mean"),
            detrend_cos_se=("detrend_cos", _se),
        )
        .sort_values("rel_year", ignore_index=True)
    )

    pre_hits = win[win["rel_year"] < 0].groupby("canonical_technology")["n_ge_76"].sum()
    z_start = win[win["rel_year"] == -window_radius].set_index("canonical_technology")["mean_cosine_xs_z"]
    z_entry = win[win["rel_year"] == 0].set_index("canonical_technology")["mean_cosine_xs_z"]
    z_end = win[win["rel_year"] == window_radius].set_index("canonical_technology")["mean_cosine_xs_z"]
    d_before = (z_entry - z_start).to_numpy()
    d_after = (z_end - z_entry).to_numpy()

    stats = {
        "n_technologies": int(len(pre_hits)),
        "window_radius": int(window_radius),
        "pct_active_before_entry": float((pre_hits >= pre_hit_threshold).mean() * 100.0),
        "n_active_before_entry": int((pre_hits >= pre_hit_threshold).sum()),
        "detrend_change_before": float(d_before.mean()),
        "detrend_before_wilcoxon_p": float(wilcoxon(d_before[d_before != 0]).pvalue) if np.any(d_before != 0) else 1.0,
        "detrend_change_after": float(d_after.mean()),
        "detrend_after_wilcoxon_p": float(wilcoxon(d_after[d_after != 0]).pvalue) if np.any(d_after != 0) else 1.0,
        "event_study_peak_rel_year": int(es.loc[es["detrend_cos_mean"].idxmax(), "rel_year"]),
    }
    return es, stats


def compute_peak_lags(
    yearly_series: pd.DataFrame,
    gartner_peaks: pd.DataFrame,
    metric: str,
    *,
    window_radius: int = 4,
    min_window_hits_col: str | None = None,
    min_window_hits: int = 20,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Compute per-technology lag (arXiv peak year minus Gartner peak year) inside [-window_radius, +window_radius] and test against 0."""
    if metric not in yearly_series.columns:
        raise ValueError(f"Metric {metric!r} not found in yearly_series")

    merged = yearly_series.merge(gartner_peaks, on="canonical_technology", how="inner")
    merged["rel_year"] = merged["year"] - merged["gartner_peak_year"]
    win = merged[merged["rel_year"].between(-window_radius, window_radius)].copy()

    expected_len = 2 * window_radius + 1
    complete_techs = win.groupby("canonical_technology")["rel_year"].nunique()
    win = win[win["canonical_technology"].isin(complete_techs[complete_techs == expected_len].index)]

    if min_window_hits_col is not None:
        if min_window_hits_col not in win.columns:
            raise ValueError(f"Hit count column {min_window_hits_col!r} missing")
        hits = win.groupby("canonical_technology")[min_window_hits_col].sum()
        win = win[win["canonical_technology"].isin(hits[hits >= min_window_hits].index)]

    if win.empty:
        raise ValueError(f"No technologies pass completeness/volume filters for metric={metric!r}")

    idx_peak = win.groupby("canonical_technology")[metric].idxmax()
    lags_df = (
        win.loc[idx_peak, ["canonical_technology", "gartner_peak_year", "year", "rel_year", metric]]
        .rename(columns={"year": "arxiv_peak_year", "rel_year": "lag_years", metric: "peak_value"})
        .sort_values(["lag_years", "canonical_technology"], ignore_index=True)
    )

    vals = lags_df["lag_years"].to_numpy(dtype=np.float64)
    sw_p = float(shapiro(vals).pvalue) if 3 <= len(vals) <= 5000 and np.std(vals) > 0 else float("nan")
    t_res = ttest_1samp(vals, 0.0) if len(vals) >= 2 and np.std(vals) > 0 else None
    nz = vals[vals != 0]
    w_p = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0

    summary = {
        "metric": metric,
        "n_technologies": int(len(vals)),
        "mean_lag_years": float(vals.mean()),
        "std_lag_years": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "median_lag_years": float(np.median(vals)),
        "pct_arxiv_leads": float((vals < 0).mean() * 100.0),
        "pct_synchronous": float((vals == 0).mean() * 100.0),
        "pct_arxiv_lags": float((vals > 0).mean() * 100.0),
        "shapiro_p": sw_p,
        "recommended_test": "one_sample_t" if (not np.isnan(sw_p) and sw_p >= 0.05) else "wilcoxon_signed_rank",
        "ttest_p": float(t_res.pvalue) if t_res is not None else float("nan"),
        "wilcoxon_p": w_p,
    }
    return lags_df, summary


def compute_event_study(
    yearly_series: pd.DataFrame,
    gartner_peaks: pd.DataFrame,
    *,
    window_radius: int = 4,
) -> pd.DataFrame:
    """Pooled event study aligned to Gartner Peak year (rel_year = 0), reporting raw and detrended trajectories."""
    merged = yearly_series.merge(gartner_peaks, on="canonical_technology", how="inner")
    merged["rel_year"] = merged["year"] - merged["gartner_peak_year"]
    win = merged[merged["rel_year"].between(-window_radius, window_radius)].copy()

    expected_len = 2 * window_radius + 1
    complete = win.groupby("canonical_technology")["rel_year"].nunique()
    win = win[win["canonical_technology"].isin(complete[complete == expected_len].index)].copy()
    if win.empty:
        raise ValueError("No technologies have complete coverage over the event-study window")

    # Within-technology standardization for raw curves; within-technology centering for cross-sectionally detrended curves.
    win["raw_cos_z"] = win.groupby("canonical_technology")["mean_cosine"].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
    )
    win["raw_s76_z"] = win.groupby("canonical_technology")["share_76"].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
    )
    win["detrend_cos"] = win.groupby("canonical_technology")["mean_cosine_xs_z"].transform(lambda s: s - s.mean())
    win["detrend_s76"] = win.groupby("canonical_technology")["share_76_xs_z"].transform(lambda s: s - s.mean())

    def _se(s: pd.Series) -> float:
        return float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0

    es = (
        win.groupby("rel_year", as_index=False)
        .agg(
            n_technologies=("canonical_technology", "nunique"),
            raw_cos_mean=("raw_cos_z", "mean"),
            raw_cos_se=("raw_cos_z", _se),
            raw_s76_mean=("raw_s76_z", "mean"),
            raw_s76_se=("raw_s76_z", _se),
            detrend_cos_mean=("detrend_cos", "mean"),
            detrend_cos_se=("detrend_cos", _se),
            detrend_s76_mean=("detrend_s76", "mean"),
            detrend_s76_se=("detrend_s76", _se),
        )
        .sort_values("rel_year", ignore_index=True)
    )
    return es


def compute_phase_correlations(
    gartner_df: pd.DataFrame,
    yearly_series: pd.DataFrame,
    *,
    year_min: int = 2010,
    year_max: int = 2025,
) -> pd.DataFrame:
    """Spearman correlation between Gartner Hype Cycle phase (1..5) and same-year arXiv metrics."""
    joined = gartner_df[gartner_df["year"].between(year_min, year_max)].merge(
        yearly_series, on=["canonical_technology", "year"], how="inner"
    )
    if joined.empty:
        raise ValueError("No overlapping (canonical_technology, year) rows for phase correlation")

    rows = []
    for metric in ("mean_cosine", "mean_cosine_xs_z", "share_76", "share_76_xs_z", "share_78", "share_78_xs_z"):
        if metric not in joined.columns:
            continue
        res = spearmanr(joined["phase_order"], joined[metric])
        rows.append(
            {
                "metric": metric,
                "n_entries": int(len(joined)),
                "spearman_rho": float(res.statistic),
                "p_value": float(res.pvalue),
            }
        )
    return pd.DataFrame(rows)


def run_lead_lag_analysis(
    gartner_path: Path,
    yearly_stats_path: Path,
    *,
    scope: str = "all_cs",
    year_min: int = 2008,
    year_max: int = 2025,
    window_radius: int = 4,
    out_summary_csv: Path | None = None,
    out_event_study_csv: Path | None = None,
) -> dict[str, object]:
    """Run the full lead/lag, event-study, and phase-correlation analysis reproducibly."""
    if not gartner_path.exists():
        raise FileNotFoundError(f"Missing Gartner parquet: {gartner_path} (run `uv run hyperxiv gartner`)")
    if not yearly_stats_path.exists():
        raise FileNotFoundError(f"Missing yearly stats parquet: {yearly_stats_path}")

    gartner_df = pd.read_parquet(gartner_path)
    yearly_raw = pd.read_parquet(yearly_stats_path)
    yearly = prepare_yearly_series(yearly_raw, scope=scope, year_min=year_min, year_max=year_max)

    peak_min = year_min + window_radius
    peak_max = year_max - window_radius
    entries = extract_gartner_first_entries(gartner_df, entry_year_min=peak_min, entry_year_max=peak_max)
    entry_es_df, entry_stats = compute_entry_event_study(yearly, entries, window_radius=window_radius)
    peaks = extract_gartner_peaks(gartner_df, peak_year_min=peak_min, peak_year_max=peak_max)

    specs = [
        ("mean_cosine", None),
        ("share_74", "n_ge_74"),
        ("share_76", "n_ge_76"),
        ("share_78", "n_ge_78"),
        ("mean_cosine_xs_z", None),
        ("share_74_xs_z", "n_ge_74"),
        ("share_76_xs_z", "n_ge_76"),
        ("share_78_xs_z", "n_ge_78"),
    ]
    summaries = []
    lag_tables: dict[str, pd.DataFrame] = {}
    for metric, hit_col in specs:
        lags_df, summ = compute_peak_lags(
            yearly,
            peaks,
            metric,
            window_radius=window_radius,
            min_window_hits_col=hit_col,
            min_window_hits=20,
        )
        summaries.append(summ)
        lag_tables[metric] = lags_df

    summary_df = pd.DataFrame(summaries)
    event_study_df = compute_event_study(yearly, peaks, window_radius=window_radius)
    phase_corr_df = compute_phase_correlations(gartner_df, yearly, year_min=max(2010, year_min), year_max=year_max)
    secular_trend_df = yearly.groupby("year", as_index=False)[["mean_cosine", "share_76", "share_78"]].mean()

    if out_summary_csv is not None:
        write_csv(summary_df, out_summary_csv)
    if out_event_study_csv is not None:
        write_csv(event_study_df, out_event_study_csv)

    return {
        "entry_event_study": entry_es_df,
        "entry_stats": entry_stats,
        "gartner_entries": entries,
        "summary": summary_df,
        "lag_tables": lag_tables,
        "event_study": event_study_df,
        "phase_correlations": phase_corr_df,
        "secular_trend": secular_trend_df,
        "gartner_peaks": peaks,
        "yearly": yearly,
        "gartner": gartner_df,
    }
