# Evals

RAGAS-based quality gate for the Hybrid GraphRAG API, run against a live server.

## What is measured

| Metric | Source | What it tells you |
|---|---|---|
| `faithfulness` | RAGAS | Are the answer's claims supported by the retrieved context? |
| `answer_relevance` | RAGAS | Does the answer address the question? |
| `context_precision` | RAGAS | Are the retrieved chunks actually useful? |
| `context_recall` | RAGAS | Did retrieval find everything needed for the reference answer? |
| `factual_correctness` | RAGAS | Does the answer match the reference answer? |
| `overall_score` | weighted mean | Single number for the gate |
| `hit_rate`, `mrr`, `recall_at_k`, `precision_at_k` | local | Was the expected document retrieved, and how high? |

The questions and reference answers come from `benchmark_dataset.json`; each
item's `document` field is the expected retrieval source.

## Run it

```bash
# API running with ENABLE_LIVE_LLM=true and GROQ_API_KEY set
python evals/run_evals.py
python evals/run_evals.py --limit 5 --skip-gate   # quick look
python evals/run_evals.py --update-baseline       # accept this run as baseline
```

`--out` writes the full report (`evals/results.json`, gitignored), including
per-question scores and retrieved sources. Exit code `0` = gate passed,
`1` = regression or floor breach.

## The gate

`evals/gate.py` compares the candidate run with `evals/baseline.json`:

- **regression**: any metric may drop by at most `regression_tolerance` (0.05)
- **floors**: absolute minimums from `thresholds` in `evals/config.json`
- a metric missing from the run only warns; a malformed (non-numeric) score fails
- NaN scores warn by default; set `"fail_on_nan": true` to make a judge failure block a merge

`evals/baseline.json` is intentionally separate from `benchmark_baseline.json`:
the latter is produced by the deterministic CI benchmark (`ENABLE_LIVE_LLM=false`,
cosine-similarity proxy), while this gate uses live RAGAS scores. They are not
comparable numbers.

## CI

`.github/workflows/evals.yml`:

1. runs the offline gate/backend tests on every push and PR;
2. spins up PostgreSQL + pgvector and Neo4j, seeds the benchmark documents,
   starts the API with `ENABLE_LIVE_LLM=true`, and runs the gate when
   `GROQ_API_KEY` is configured as a repository secret.

Add a branch protection rule on `main` requiring `Evals / RAGAS eval gate` so a
failing evaluation blocks the merge.
