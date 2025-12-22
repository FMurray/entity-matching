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

## Vector retrieval benchmark (latency + recall@k)
This repo also includes a small runner for **vector search benchmarking** (ANN index latency + recall),
separate from the classic entity-resolution (block→score) runner.

- Entry point: `entity_matching.bench.run_vector_benchmark`
- You provide a `VectorRetriever` implementation that calls your vector index (Databricks Vector Search, etc.)
- You can sweep `top_k` by changing `VectorBenchmarkConfig.top_k`

### Databricks Vector Search: Spark-parallel load test (QPS + recall@k for ~40k queries)
If you want a **Spark (PySpark) version** of the Databricks Vector Search load test (parallelized across
Spark partitions/executors), use:

- Runner: `entity_matching.bench.spark_vector_search_runner.run_spark_vector_search_benchmark`
- Config: `entity_matching.bench.spark_vector_search_runner.SparkVectorSearchBenchmarkConfig`

Example (Databricks notebook):

```python
from entity_matching.utils import get_spark_session
from entity_matching.bench.spark_vector_search_runner import (
    SparkVectorSearchBenchmarkConfig,
    run_spark_vector_search_benchmark,
)

spark = get_spark_session(profile="YOUR_PROFILE")  # or use the notebook-provided `spark`

cfg = SparkVectorSearchBenchmarkConfig(
    workspace_url="https://YOUR_WORKSPACE_HOST",  # e.g. https://dbc-xxxx.cloud.databricks.com
    service_principal_client_id=dbutils.secrets.get("scope", "sp_client_id"),
    service_principal_client_secret=dbutils.secrets.get("scope", "sp_client_secret"),
    dataset_name="my_dataset",
    endpoint_name="YOUR_VECTOR_SEARCH_ENDPOINT",
    index_name="YOUR_INDEX_NAME",
    queries_table="catalog.schema.my_queries",  # columns: id, embedding
    labels_table="catalog.schema.my_labels",    # columns: id, corpus_id, [label]
    top_k=10,
    query_id_col="id",
    query_vector_col="embedding",
    corpus_id_col="corpus_id",
    label_col="label",
    index_id_col="id",
)

res = run_spark_vector_search_benchmark(spark=spark, cfg=cfg, limit_queries=40_000)
res.metrics
```

Notes:
- **QPS** is measured as `n_queries / driver_wall_time_seconds` for the Spark job.
- **Recall@k** is computed as “at least one relevant ID in the top‑k” using the labels table.
- If you want to explicitly tune concurrency, set `SparkVectorSearchBenchmarkConfig.n_partitions`.

If your source table does **not** already have embeddings, you can have the runner generate them with
`ai_query(...)` and optionally materialize them to a Delta table (so embedding creation time is not
included in the Vector Search QPS timing):

```python
cfg = SparkVectorSearchBenchmarkConfig(
    workspace_url="https://YOUR_WORKSPACE_HOST",
    service_principal_client_id=dbutils.secrets.get("scope", "sp_client_id"),
    service_principal_client_secret=dbutils.secrets.get("scope", "sp_client_secret"),
    dataset_name="my_dataset",
    endpoint_name="YOUR_VECTOR_SEARCH_ENDPOINT",
    index_name="YOUR_INDEX_NAME",
    queries_table=None,
    labels_table=None,  # QPS/latency only
    queries_source_table="catalog.schema.source_table",
    source_id_col="id",
    source_text_col="txt_rep",
    embedding_model_name="databricks-gte-large-en",
    materialized_queries_table="catalog.schema.vs_queries_40000",  # optional but recommended
)
```

### Databricks Vector Search: Locust (pure-Python) load test (no Spark)
If you want to eliminate **Spark overhead** and benchmark the Vector Search endpoint directly, use the
Locust runner (inspired by Databricks’ recommended approach: [Load test vector search endpoints](https://docs.databricks.com/aws/en/vector-search/vector-search-endpoint-load-test)).

1. Install optional deps:

```bash
uv pip install -e '.[bench]'
```

2. Create a payload file (`input.json`). Example:

```json
{
  "query_vector": [0.1, 0.2, 0.3],
  "num_results": 10,
  "columns": ["id"]
}
```

3. Set env vars (prefer Secrets in Databricks):

```bash
export VECTOR_SEARCH_ENDPOINT_NAME="YOUR_VECTOR_SEARCH_ENDPOINT"
export VECTOR_SEARCH_INDEX_NAME="YOUR_INDEX_NAME"
export VECTOR_SEARCH_INPUT_JSON="/path/to/input.json"

export DATABRICKS_WORKSPACE_URL="https://dbc-xxxx.cloud.databricks.com"
export DATABRICKS_SP_CLIENT_ID="..."
export DATABRICKS_SP_CLIENT_SECRET="..."
```

4. Run the benchmark:

```bash
entity-matching-locust-vs \
  --host "$DATABRICKS_WORKSPACE_URL" \
  --users 200 \
  --spawn-rate 50 \
  --run-time 5m \
  --processes -1 \
  --csv-prefix artifacts/locust_vs
```

Notes:
- By default the locustfile uses the REST path:
  `/api/2.0/vector-search/endpoints/{endpoint_name}/indexes/{index_name}/query`.
  If your workspace expects a different route, set `VECTOR_SEARCH_QUERY_PATH`.
- If you already have a bearer token, you can skip OAuth by setting `DATABRICKS_TOKEN`.

## Databricks Asset Bundle: run benchmarks as `python_wheel_task` (serverless + classic)
This repo’s bundle (`databricks.yml`) defines **single-task benchmark jobs** so runs don’t interfere
with each other (Databricks Job tasks run in parallel by default).

Jobs:
- **`entity-matching-bench-locust-vs`**: Locust Vector Search (`entity-matching-locust-vs`)
- **`entity-matching-bench-spark-vs`**: Spark Vector Search (`entity-matching-spark-vs`)

Each run logs params + metrics to **MLflow** (experiment name is configurable). This follows
Databricks’ wheel-task approach: [Build a Python wheel file using Databricks Asset Bundles](https://docs.databricks.com/aws/en/dev-tools/bundles/python-wheel).

### Run

```bash
databricks bundle validate

databricks bundle deploy --target dev \
  --var vs_endpoint_name="YOUR_ENDPOINT" \
  --var vs_index_name="YOUR_INDEX" \
  --var queries_table="catalog.schema.vs_queries" \
  --var secret_scope="YOUR_SECRET_SCOPE" \
  --var sp_client_id_key="sp_client_id" \
  --var sp_client_secret_key="sp_client_secret" \
  --var mlflow_experiment_name="/Shared/entity-matching/benchmarks"

# Run ONE benchmark job at a time:
databricks bundle run --target dev entity-matching-bench-spark-vs
# or:
databricks bundle run --target dev entity-matching-bench-locust-vs
```

### Helper: generate deploy/run commands from a `.env`
There’s a convenience script that reads a `.env` file and prints (or executes) the bundle commands:

1. Copy the example env file:

```bash
cp scripts/benchmarks.env.example .env
```

2. Edit `.env` with your values.

3. Print the commands:

```bash
python scripts/run_benchmarks.py --benchmark spark-vs
```

4. Execute deploy + run:

```bash
python scripts/run_benchmarks.py --benchmark spark-vs --execute
```

### Notes
- **Locust payload**: the helper script base64-encodes your JSON into `vs_payload_b64` to avoid `databricks bundle --var` parsing issues.
- **Selecting knobs**: prefer passing benchmark parameters as bundle vars via the helper script:

```bash
# Spark VS: override top_k and partitions
python scripts/run_benchmarks.py --benchmark spark-vs \
  --top-k 50 \
  --n-partitions 200

# Or pass arbitrary bundle vars (anything declared in databricks.yml):
python scripts/run_benchmarks.py --benchmark spark-vs \
  --var spark_top_k=50 \
  --var spark_limit_queries=40000

# Locust VS: override users/spawn rate/run time
python scripts/run_benchmarks.py --benchmark locust-vs \
  --locust-users 200 \
  --locust-spawn-rate 50 \
  --locust-run-time 5m
```

- **Serverless vs classic**: if you want to compare compute types, run jobs separately (and/or add classic-cluster variants); avoid running multiple benchmarks concurrently.
- **Secrets**: for Databricks Jobs, the benchmark runners can fetch the service principal credentials from the secret store using `dbutils.secrets.get(scope, key)` (configure via bundle vars `secret_scope`, `sp_client_id_key`, `sp_client_secret_key`).



