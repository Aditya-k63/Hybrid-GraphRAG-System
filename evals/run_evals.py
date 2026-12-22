"""Run the RAGAS eval gate against a running Hybrid GraphRAG API.

Usage:
    python evals/run_evals.py --base-url http://127.0.0.1:8000
    python evals/run_evals.py --limit 5 --skip-gate
    python evals/run_evals.py --update-baseline

Exit code 0 = gate passed, 1 = gate failed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

if __package__ in (None, ""):  # allow `python evals/run_evals.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals import retrieval_metrics
from evals.gate import compare, load_json

ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = EVALS_DIR / "config.json"
DEFAULT_DATASET = ROOT / "benchmark_dataset.json"
DEFAULT_BASELINE = EVALS_DIR / "baseline.json"
DEFAULT_OUT = EVALS_DIR / "results.json"

ANSWER_METRICS = (
    "faithfulness",
    "answer_relevance",
    "context_precision",
    "context_recall",
    "factual_correctness",
    "overall_score",
)


def _git_sha() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def wait_for_health(base_url: str, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        try:
            response = requests.get(f"{base_url}/health", timeout=5)
            if response.status_code == 200:
                print(f"[health] API ready: {response.json()}")
                return
            last_error = f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(2)
    raise SystemExit(f"API at {base_url} did not become healthy: {last_error}")


def query(
    base_url: str,
    api_key: str,
    item: dict,
    top_k: int,
    timeout: float,
    retries: int = 3,
) -> dict:
    payload = {
        "question": item["question"],
        "top_k": top_k,
        "use_graph": True,
        "ground_truth": item.get("ground_truth", ""),
    }
    headers = {"X-API-Key": api_key}
    for attempt in range(retries):
        try:
            response = requests.post(
                f"{base_url}/evaluate-query",
                json=payload,
                headers=headers,
                timeout=timeout,
            )
            if response.status_code == 200:
                return response.json()
            if response.status_code in (429, 500, 502, 503):
                wait = 2 ** (attempt + 1)
                print(f"  retry {attempt + 1}/{retries}: HTTP {response.status_code}, waiting {wait}s")
                time.sleep(wait)
                continue
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"  retry {attempt + 1}/{retries}: {exc}")
            time.sleep(2 ** (attempt + 1))
    return {"error": "request failed after retries"}


def _mean(values: list[float]) -> float:
    values = [value for value in values if isinstance(value, (int, float))]
    return round(sum(values) / len(values), 4) if values else 0.0


def run(args: argparse.Namespace) -> dict:
    config = load_json(args.config)
    settings = config.get("settings", {})
    dataset = load_json(args.dataset)
    if args.limit:
        dataset = dataset[: args.limit]
    top_k = int(settings.get("top_k", 5))

    wait_for_health(args.base_url, timeout=args.health_timeout)

    rows: list[dict] = []
    for item in dataset:
        result = query(
            args.base_url, args.api_key, item, top_k, args.timeout
        )
        if "error" in result:
            print(f"Q{item.get('id')}: {result['error']}")
            continue
        sources = result.get("sources") or []
        expected = [item["document"]] if item.get("document") else []
        retrieval = retrieval_metrics.score_question(sources, expected, k=top_k)
        row = {
            "id": item.get("id"),
            "question": item["question"],
            "ground_truth": item.get("ground_truth", ""),
            "answer": result.get("answer", ""),
            "sources": sources,
            "contexts": result.get("contexts") or [],
            "retrieval_type": result.get("retrieval_type"),
            "retrieval": retrieval,
        }
        for name in ANSWER_METRICS:
            if result.get(name) is not None:
                row[name] = result[name]
        rows.append(row)
        print(
            f"Q{item.get('id')}: hit_rate={retrieval['hit_rate']:.2f} "
            f"faithfulness={row.get('faithfulness', float('nan'))}"
        )

    metrics = retrieval_metrics.aggregate([row["retrieval"] for row in rows])
    for name in ANSWER_METRICS:
        values = [row[name] for row in rows if name in row]
        if values:
            metrics[name] = _mean(values)

    return {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "base_url": args.base_url,
        "metrics": metrics,
        "per_question": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAG evals against the API")
    parser.add_argument("--base-url", default=os.getenv("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", "change-me-in-production"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--health-timeout", type=float, default=120.0)
    parser.add_argument("--skip-gate", action="store_true")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args(argv)

    payload = run(args)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nResults written to {out_path}")
    print("-" * 60)
    for name, value in sorted(payload["metrics"].items()):
        print(f"  {name:>18}: {value:.4f}")
    print("-" * 60)

    if args.update_baseline:
        baseline = {
            "version": 1,
            "updated_at": payload["generated_at"],
            "git_sha": payload["git_sha"],
            "metrics": payload["metrics"],
        }
        Path(args.baseline).write_text(json.dumps(baseline, indent=2), encoding="utf-8")
        print(f"Baseline updated: {args.baseline}")
        return 0

    if args.skip_gate:
        return 0

    config = load_json(args.config)
    baseline_path = Path(args.baseline)
    baseline = load_json(baseline_path) if baseline_path.exists() else None
    passed, lines = compare(
        baseline,
        payload,
        thresholds=config.get("thresholds"),
        tolerance=float(config.get("regression_tolerance", 0.05)),
        fail_on_nan=bool(config.get("fail_on_nan", False)),
    )
    print("=" * 66)
    print("RAG EVAL REGRESSION GATE")
    print("=" * 66)
    print(f"baseline : {args.baseline} ({'found' if baseline else 'missing - floors only'})")
    for line in lines:
        print(f"  {line}")
    print("=" * 66)
    print("Gate PASSED" if passed else "Gate FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
