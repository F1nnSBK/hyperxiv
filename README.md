# hyperxiv

Research code, curated datasets, and analysis notebooks investigating the relationship between Gartner Hype Cycles and computer science preprints on arXiv.

**Research question:** Does AI research on arXiv lead Gartner Hype Cycles, or follow them?

## Summary of Findings

1. **Method comparison (held-out test set, 50 papers / 500 paper-technology pairs):**
   Zero-shot evaluation with `gpt-oss-120b` (3-run median self-consistency) achieves the strongest agreement with the human-consensus gold set (`kappa_lin = 0.712`, `Core F1 = 0.597`, `Core Recall = 0.958`), significantly outperforming exact keyword matching (`kappa_lin = 0.127`), TF-IDF (`0.277`), and EmbeddingGemma 2 (`0.246` raw / `0.227` z-normalized; all exact McNemar `p < 1e-3`). However, scaling `gpt-oss-120b` to the full corpus is prohibitive (~53 days for 3 runs), so full-corpus time series use EmbeddingGemma 2 (~2.5 hours on an NVIDIA L4).

| Method | Accuracy | Kappa | Linear Kappa | Core Kappa | Core F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact keyword | 0.848 | 0.104 | 0.127 | 0.214 | 0.222 | - |
| TF-IDF | 0.754 | 0.247 | 0.277 | 0.222 | 0.242 | 0.702 |
| EmbeddingGemma 2 (raw) | 0.794 | 0.213 | 0.246 | 0.347 | 0.364 | 0.673 |
| EmbeddingGemma 2 (z-norm) | 0.828 | 0.158 | 0.227 | 0.300 | 0.333 | 0.725 |
| gpt-oss-120b (3-run median) | 0.892 | 0.594 | 0.712 | 0.569 | 0.597 | - |
| Human annotators (pre-consensus) | 0.870 | 0.431 | 0.465 | 0.254 | 0.281 | - |

2. **Research vs. Hype Cycle timing (861,795 `cs.*` papers, 2008 to 2025; 44 Gartner charts, 530 technologies):**
   Across 300 technologies with symmetric +/-4-year windows around their first Gartner appearance (`t = 0`), 73.7% already have at least 10 semantically close arXiv papers prior to Gartner entry (82.7% excluding `Emerging Technologies`). Relative attention standardized across all 530 technologies rises from `t = -2`, peaks at `t = 0` (`+0.0109`), and declines significantly toward `t = +4` (Wilcoxon `p = 0.00049`), while raw corpus-normalized paper shares continue to grow monotonically without a trough.

## Repository Structure

```text
src/hyperxiv/
  corpus/       arXiv metadata preprocessing and yearly statistics
  gartner/      Gartner Hype Cycle validation, alias resolution, Parquet export
  gold/         gold-set sampling, HTML labeler, agreement metrics, LLM judge, method benchmark
  analysis/     pooled event-study and lead/lag timing analysis
data/
  external/gartner/  transcribed chart metadata (hype_cycles.json) and alias map (aliases.json)
  processed/         frozen gold set and pre-aggregated corpus statistics for offline reproduction
outputs/
  llm_judge/         raw 3-run gpt-oss-120b outputs (seeds 42, 43, 44)
  tables/            blind labeling sheet, independent annotator exports, consensus log
notebooks/
  01_arxiv_snapshot_stats.ipynb   arXiv cs.* growth and category distribution
  02_gold_llm_judge.ipynb         LLM judge stability across 3 runs
  03_gold_agreement.ipynb         inter-annotator agreement, consensus, human vs. LLM
  04_method_comparison.ipynb      benchmark of lexical, embedding, and LLM methods
  05_error_analysis.ipynb         failure modes and disagreement breakdown
  06_hype_cycle_lead_lag.ipynb    pooled entry and peak event studies across 530 technologies
  embeddings/                     Colab L4 corpus encoding and t-SNE exploration
tests/                            unit test suite (37 tests)
```

## Setup & Reproduction

See [SETUP.md](SETUP.md) for environment setup (`uv sync`, `nbstripout`) and placement of the full arXiv Kaggle snapshot. Notebooks `02` through `06` and the test suite run fully offline using the versioned artifacts in `data/processed/`, `data/external/gartner/`, and `outputs/`.

```bash
uv sync

# Run unit tests
uv run python -m unittest discover -s tests -v

# CLI pipeline commands
uv run hyperxiv paths            # verify data paths
uv run hyperxiv gartner          # validate Gartner JSON + aliases -> gartner_hype_cycles.parquet
uv run hyperxiv snapshot-stats   # aggregate arXiv papers by category and year
uv run hyperxiv preprocess       # filter arXiv snapshot to cs.* -> arxiv_papers.parquet
uv run hyperxiv gold-sample      # sample 100 cs.AI (2023-2025) papers -> gold_labeling_sheet.csv
uv run hyperxiv llm-judge        # rebuild LLM labels from outputs/llm_judge/ (or query vLLM)
uv run hyperxiv gold-agreement   # compute inter-annotator agreement and disagreement table
uv run hyperxiv gold-set         # build data/processed/gold_set.parquet
```

To query an OpenAI-compatible vLLM endpoint instead of reusing the archived runs in `outputs/llm_judge/`, set `HYPERXIV_LLM_BASE_URL`, `HYPERXIV_LLM_MODEL`, and `HYPERXIV_LLM_API_KEY`.

## Data Sources & Attribution

- **arXiv Metadata Snapshot:** Cornell University on Kaggle (`https://www.kaggle.com/datasets/Cornell-University/arxiv`), snapshot of December 5, 2026 (3,283,256 total records; 1,071,134 `cs.*` papers; 861,795 in full years 2008 to 2025). Licensed under CC0 1.0 by arXiv/Cornell University.
- **Gartner Hype Cycle Transcriptions:** [`data/external/gartner/hype_cycles.json`](data/external/gartner/hype_cycles.json) contains manual metadata transcriptions (technology name, phase, curve order, time-to-plateau) of 44 publicly accessible charts from 2010 to 2026 (1,400 entries, 559 raw names mapped via 29 explicit orthographic/abbreviation aliases in [`aliases.json`](data/external/gartner/aliases.json) to 530 canonical technology labels). Only official Gartner source URLs are retained; secondary third-party image mirrors have been omitted.
  *Disclaimer:* Independent transcription of publicly available charts for academic research purposes; not affiliated with or endorsed by Gartner, Inc. Hype Cycle is a registered trademark of Gartner, Inc.
- **Gold Set:** 100 randomly sampled primary `cs.AI` papers (2023 to 2025, seed 42) annotated independently by both authors across 10 target technologies from the *Hype Cycle for Artificial Intelligence* 2024 on a 3-point ordinal scale (`0` Unrelated, `1` Mention, `2` Core), with all 124 disagreements resolved by consensus and split 50/50 at the paper level into validation and test sets.

## License

The source code and notebooks in this repository are released under the [MIT License](LICENSE). Third-party data follow their own terms: the arXiv metadata snapshot is released under CC0 1.0, and the Gartner Hype Cycle transcriptions in `data/external/gartner/` are factual research transcriptions not licensed under MIT.

## Authors

Darian Dieck and Finn Hertsch (DHBW Ravensburg, Natural Language Processing seminar, 2026). The accompanying seminar paper is submitted separately and is not hosted in this repository.

## Presentation

The slides of the final presentation (December 18, 2026, in German) are available as a PDF: [`presentation/hyperxiv.pdf`](presentation/hyperxiv.pdf).
