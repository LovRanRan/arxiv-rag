"""End-to-end smoke test: run the full RAG pipeline on 3 sample queries.

Usage:
    python scripts/run_e2e_test.py

Tests the complete flow: query → hybrid retrieve → rerank → generate → cite.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.rag_pipeline import RAGPipeline


SMOKE_QUERIES = [
    "What is Retrieval-Augmented Generation?",
    "How does Self-RAG decide when to retrieve?",
    "What is the ReAct framework and how does it work?",
]


def main():
    print("Loading pipeline...")
    pipeline = RAGPipeline.from_saved()

    print("\n" + "=" * 70)
    print("END-TO-END RAG PIPELINE TEST")
    print("=" * 70)

    all_passed = True

    for i, query in enumerate(SMOKE_QUERIES, 1):
        print(f"\n{'─' * 70}")
        print(f"Query {i}: {query}")
        print(f"{'─' * 70}")

        try:
            result = pipeline.query(query)

            print(f"\n📝 Answer ({len(result['answer'])} chars):")
            print(f"   {result['answer'][:300]}...")

            print(f"\n📚 Sources ({len(result['sources'])}):")
            for s in result["sources"]:
                print(f"   [{s['id']}] {s['paper_title'][:50]}... — {s['section']}")

            print(f"\n📊 Stats: {result['usage'].get('total_tokens', '?')} tokens, "
                  f"model={result['model']}")

            # Validation checks
            assert result["answer"], "Answer is empty"
            assert len(result["sources"]) > 0, "No sources returned"
            assert result["usage"], "No usage stats"
            print("\n   ✅ PASSED")

        except Exception as e:
            print(f"\n   ❌ FAILED: {e}")
            all_passed = False

    print(f"\n{'=' * 70}")
    if all_passed:
        print("✅ ALL TESTS PASSED — Pipeline is working end-to-end!")
    else:
        print("❌ SOME TESTS FAILED — Check errors above.")
    print("=" * 70)


if __name__ == "__main__":
    main()
