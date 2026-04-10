"""Run full RAG evaluation pipeline.

Usage:
    python scripts/run_eval.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.rag_pipeline import RAGPipeline
from src.evaluation.eval_harness import EvalHarness


def main():
    pipeline = RAGPipeline.from_saved()
    harness = EvalHarness(pipeline)

    # Run eval
    results = harness.run_eval()

    # Print report
    harness.print_report(results)

    # Save results
    harness.save_results(results)


if __name__ == "__main__":
    main()
