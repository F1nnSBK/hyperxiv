"""Project paths."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("HYPERXIV_DATA_DIR", ROOT / "data"))

ARXIV_SNAPSHOT = DATA_DIR / "raw" / "arxiv-metadata-oai-snapshot.json"
GARTNER_DIR = ROOT / "data" / "external" / "gartner"
GARTNER_RAW = GARTNER_DIR / "hype_cycles.json"
GARTNER_ALIASES = GARTNER_DIR / "aliases.json"

INTERIM_DIR = DATA_DIR / "interim"
OUTPUTS_DIR = ROOT / "outputs"
ARXIV_CATEGORY_YEAR_COUNTS = INTERIM_DIR / "arxiv_category_year_counts.parquet"
ARXIV_YEAR_COUNTS = INTERIM_DIR / "arxiv_year_counts.parquet"
ARXIV_PAPERS = INTERIM_DIR / "arxiv_papers.parquet"
GARTNER_HYPE_CYCLES = INTERIM_DIR / "gartner_hype_cycles.parquet"
GOLD_SAMPLE = INTERIM_DIR / "gold_sample.parquet"
GOLD_LABELING_SHEET = OUTPUTS_DIR / "tables" / "gold_labeling_sheet.csv"
# Human gold labels: one export per annotator from the HTML labeler, file name as the labeler saves it.
GOLD_ANNOTATIONS = {name: OUTPUTS_DIR / "tables" / f"gold_labeling_sheet_{name}.csv" for name in ("darian", "finn")}
# Disagreements between the annotators; `final` and `note` are filled in by hand after the discussion.
GOLD_DISAGREEMENTS = OUTPUTS_DIR / "tables" / "gold_disagreements.csv"
# Final gold set, versioned in Git (under ROOT, independent of HYPERXIV_DATA_DIR).
GOLD_SET = ROOT / "data" / "processed" / "gold_set.parquet"
# Compact EmbeddingGemma 2 gold scores (10 KB) and cs.AI 2023-2025 background stats (<1 KB), versioned for offline reproducibility.
GOLD_EMBEDDING_SCORES = ROOT / "data" / "processed" / "gold_embeddinggemma2_scores.parquet"
TARGET10_BG_STATS = ROOT / "data" / "processed" / "target10_bg_stats.csv"
# Pre-aggregated yearly EmbeddingGemma 2 similarity stats across all 530 Gartner technologies (388 KB, versioned).
ARXIV_GARTNER_YEARLY_STATS = ROOT / "data" / "processed" / "arxiv_gartner530_yearly_stats.parquet"
LABEL_POLICY = ROOT / "src" / "hyperxiv" / "gold" / "LABEL_POLICY.md"
# Raw LLM judge runs live in Git (outputs/llm_judge/), so the labels can be rebuilt outside the university network.
GOLD_LLM_JUDGE_RUNS_DIR = OUTPUTS_DIR / "llm_judge"
GOLD_LLM_JUDGE_RUNS = tuple(GOLD_LLM_JUDGE_RUNS_DIR / f"run_{k}.json" for k in (1, 2, 3))
GOLD_LLM_JUDGE_LABELS = INTERIM_DIR / "gold_llm_judge_labels.parquet"

# LLM judge server (vLLM, OpenAI-compatible). Override via env vars, e.g. from outside the university network.
LLM_BASE_URL = os.getenv("HYPERXIV_LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.getenv("HYPERXIV_LLM_API_KEY", "EMPTY")
LLM_MODEL = os.getenv("HYPERXIV_LLM_MODEL") or None
