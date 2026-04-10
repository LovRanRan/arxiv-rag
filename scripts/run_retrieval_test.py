"""Test retrieval quality: Dense-only vs Hybrid (Dense + BM25 + RRF).

Usage:
    python scripts/run_retrieval_test.py

Runs 10 test queries and compares dense-only vs hybrid retrieval,
showing how BM25 contributes exact keyword matches that dense misses.
"""

import sys
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever

# 10 test queries covering different retrieval challenges
TEST_QUERIES = [
    # Semantic queries (dense should excel)
    "What is retrieval-augmented generation and how does it work?",
    "How do language models decide when to retrieve external knowledge?",
    "What are the main challenges of building production RAG systems?",
    # Keyword-heavy queries (BM25 should help)
    "REALM pre-training approach",
    "DPR dense passage retrieval",
    "Self-RAG critic tokens",
    # Mixed queries
    "How does the ReAct framework combine reasoning and acting?",
    "What evaluation metrics are used for RAG systems?",
    "Comparison of adaptive retrieval strategies for different query types",
    "How to improve faithfulness and reduce hallucination in generated answers?",
]


def main():
    # Load retriever
    retriever = HybridRetriever.from_saved()
    top_k = 5

    print("\n" + "=" * 80)
    print("RETRIEVAL COMPARISON: Dense-Only vs Hybrid (Dense + BM25 + RRF)")
    print("=" * 80)

    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"\n{'─' * 80}")
        print(f"Query {i}: {query}")
        print(f"{'─' * 80}")

        # Dense-only
        dense_results = retriever.search(query, top_k=top_k, mode="dense_only")
        # Hybrid
        hybrid_results = retriever.search(query, top_k=top_k, mode="hybrid")

        print(f"\n  📘 Dense-only top {top_k}:")
        for r in dense_results:
            print(
                f"    #{r['rank']} (score: {r['score']:.4f}) "
                f"[{r['metadata']['section_heading'][:30]}] "
                f"{r['metadata']['paper_title'][:45]}..."
            )

        print(f"\n  📗 Hybrid top {top_k}:")
        for r in hybrid_results:
            source_tag = {"both": "🔵🟢", "dense": "🔵", "sparse": "🟢"}[r["sources"]]
            print(
                f"    #{r['rank']} (rrf: {r['score']:.5f}) {source_tag} "
                f"[{r['metadata']['section_heading'][:30]}] "
                f"{r['metadata']['paper_title'][:45]}..."
            )

        # Check overlap
        dense_ids = {r["metadata"]["chunk_id"] for r in dense_results}
        hybrid_ids = {r["metadata"]["chunk_id"] for r in hybrid_results}
        overlap = dense_ids & hybrid_ids
        new_from_bm25 = hybrid_ids - dense_ids

        print(f"\n  📊 Overlap: {len(overlap)}/{top_k} | New from BM25: {len(new_from_bm25)}")

    print(f"\n{'=' * 80}")
    print("Legend: 🔵 = from dense | 🟢 = from BM25 | 🔵🟢 = appeared in both")
    print("=" * 80)


if __name__ == "__main__":
    main()
