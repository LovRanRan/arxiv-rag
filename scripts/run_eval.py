"""Run full RAG evaluation pipeline.

Usage:
    python scripts/run_eval.py                # Run all queries in hybrid mode
    python scripts/run_eval.py --limit 5      # Smoke test on 5 queries
    python scripts/run_eval.py --mode dense_only
    python scripts/run_eval.py --out data/processed/eval_results_hybrid.json
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.eval_harness import EvalHarness, load_eval_dataset  # noqa: E402
from src.generation.rag_pipeline import RAGPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation harness")
    parser.add_argument("--limit", type=int, default=None, help="Cap queries")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense_only", "sparse_only"],
        default="hybrid",
    )
    parser.add_argument("--out", type=str, default=None, help="Results JSON path")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Custom dataset JSON path (defaults to data/eval/eval_dataset.json)",
    )
    args = parser.parse_args()

    pipeline = RAGPipeline.from_saved()
    harness = EvalHarness(pipeline)

    dataset = load_eval_dataset(args.dataset) if args.dataset else None

    results = harness.run_eval(dataset=dataset, limit=args.limit, mode=args.mode)
    harness.print_report(results)
    harness.save_results(results, path=args.out)


if __name__ == "__main__":
    main()
