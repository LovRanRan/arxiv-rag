"""Run a chunk of the evaluation dataset and save incrementally.

Designed for environments where a full 50-query run (~10 min) exceeds
the shell timeout. Each call processes a slice [start:end) and merges
its results into a shared JSON file.

Usage:
    python scripts/run_eval_chunk.py --start 0 --end 3 --out data/processed/eval_results_hybrid.json
    python scripts/run_eval_chunk.py --start 3 --end 6 --out data/processed/eval_results_hybrid.json
    ... etc.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.eval_harness import EvalHarness, load_eval_dataset  # noqa: E402
from src.generation.rag_pipeline import RAGPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument(
        "--out",
        required=True,
        help="Path to merged results JSON (will be created/updated)",
    )
    parser.add_argument("--dataset", type=str, default=None)
    args = parser.parse_args()

    pipeline = RAGPipeline.from_saved()
    harness = EvalHarness(pipeline)

    full_dataset = load_eval_dataset(args.dataset)
    chunk = full_dataset[args.start : args.end]
    print(f"Running chunk [{args.start}:{args.end}) -> {len(chunk)} queries")

    chunk_result = harness.run_eval(dataset=chunk, mode=args.mode)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Merge with existing results
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        by_id = {r["id"]: r for r in existing.get("per_query", [])}
    else:
        existing = {
            "per_query": [],
            "aggregate": {},
            "num_queries": 0,
            "mode": args.mode,
            "total_latency_s": 0.0,
            "judge_model": harness.judge_model,
        }
        by_id = {}

    for r in chunk_result["per_query"]:
        by_id[r["id"]] = r

    merged_per_query = sorted(by_id.values(), key=lambda r: r["id"])
    merged_total_latency = existing.get("total_latency_s", 0.0) + chunk_result["total_latency_s"]

    merged = {
        "per_query": merged_per_query,
        "aggregate": harness._aggregate(merged_per_query),
        "num_queries": len(merged_per_query),
        "mode": args.mode,
        "total_latency_s": round(merged_total_latency, 2),
        "judge_model": harness.judge_model,
    }

    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    print(f"Wrote {len(merged_per_query)} total results to {out_path}")

    # Print a compact aggregate snapshot
    agg = merged["aggregate"]
    print(
        f"  hit={agg['retrieval_hit']['mean']:.3f}  "
        f"faith={agg['faithfulness']['mean']:.3f}  "
        f"rel={agg['answer_relevance']['mean']:.3f}  "
        f"corr={agg['answer_correctness']['mean']:.3f}"
    )


if __name__ == "__main__":
    main()
