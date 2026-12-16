# Setup

After cloning run the following once:

    uv sync
    uv run nbstripout --install

nbstripout removes notebook outputs before commits. Local outputs are kept of course.

check:

    uv run nbstripout --status


expected:
    
    nbstripout is installed in repository

## Data

`data/` (except the versioned `data/external/gartner/` reference files), `outputs/` and `models/` are gitignored, so create the remaining local folders:

    data/
      raw/         original data, never modified
      external/    third-party data (`gartner/` is tracked in Git)
      interim/     intermediate results (filtered, cleaned)
      processed/   final datasets used for analysis
    outputs/
      figures/
      tables/
    models/

### arXiv dataset

Download the arXiv metadata snapshot from Kaggle

https://www.kaggle.com/datasets/Cornell-University/arxiv?resource=download

Place the JSON file here:

    data/raw/

Alternatively: keep the data somewhere else (e.g. an external drive), set `HYPERXIV_DATA_DIR` env-variable to a folder with the same structure as `data/`.

## Smoke test

    uv run hyperxiv paths

Expected: all four lines start with `ok`.

    ok       <project>/data
    ok       <project>/data/raw/arxiv-metadata-oai-snapshot.json
    ok       <project>/data/external/gartner/hype_cycles.json
    ok       <project>/data/external/gartner/aliases.json

`missing` means the folder or the file is not where `hyperxiv` expects it.
