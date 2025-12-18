# entity-matching

Small utility repo for experimenting with entity matching methods and benchmarking them.

## Goals
- Keep **matching logic** independent from **data access** (local files vs Databricks Unity Catalog).
- Make experiments **reproducible** (configs + consistent benchmark outputs).
- Support a **notebook-first** workflow, with optional script/CLI runners later.

## Quick start (local)
1. Install:

```bash
uv pip install -e .
```

2. Run the hello world entrypoint:

```bash
uv run python main.py
```

## Project layout
- `src/entity_matching/`: core library (datasets, preprocessing, blocking, models, eval, benchmark runner)
- `configs/`: dataset + method + run configs (YAML)
- `notebooks/`: exploration + benchmark notebooks
- `data/`: small local example data (optional)
- `artifacts/`: benchmark outputs (metrics JSON/CSV, plots)


