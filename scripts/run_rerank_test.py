"""Test reranking: compare Dense-only vs Hybrid vs Hybrid+Reranker.

Usage:
    python scripts/run_rerank_test.py

Requires COHERE_API_KEY in .env.
"""

import sys
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CohereReranker

TEST_QUERIES = [
    "What is retrieval-augmented generation and how does it work?",
    "How does Self-RAG use critic tokens to improve generation?",
    "REALM pre-training approach for knowledge-intensive tasks",
    "How does the ReAct framework combine reasoning and acting?",
    "What are the differences between adaptive and fixed retrieval strategies?",
]


def main():
    retriever = HybridRetriever.from_saved()
    reranker = CohereReranker()
    top_k = 5

    print("\n" + "=" * 90)
    print("RETRIEVAL COMPARISON: Dense-only vs Hybrid vs Hybrid + Reranker")
    print("=" * 90)

    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"\n{'─' * 90}")
        print(f"Query {i}: {query}")
        print(f"{'─' * 90}")

        # Three modes
        dense_results = retriever.search(query, top_k=top_k, mode="dense_only")
        hybrid_results = retriever.search(query, top_k=20, mode="hybrid")
        reranked_results = reranker.rerank(query, hybrid_results, top_k=top_k)

        print(f"\n  📘 Dense-only top {top_k}:")
        for r in dense_results:
            print(
                f"    #{r['rank']} (score: {r['score']:.4f}) "
                f"[{r['metadata']['section_heading'][:25]}] "
                f"{r['metadata']['paper_title'][:40]}..."
            )

        print(f"\n  📗 Hybrid top {top_k}:")
        for r in hybrid_results[:top_k]:
            print(
                f"    #{r['rank']} (rrf: {r['score']:.5f} | src: {r['sources']}) "
                f"[{r['metadata']['section_heading'][:25]}] "
                f"{r['metadata']['paper_title'][:40]}..."
            )

        print(f"\n  📙 Hybrid + Reranker top {top_k}:")
        for r in reranked_results:
            print(
                f"    #{r['rank']} (rerank: {r['rerank_score']:.4f} | was #{r['original_rank']}) "
                f"[{r['metadata']['section_heading'][:25]}] "
                f"{r['metadata']['paper_title'][:40]}..."
            )

        # Show rank changes from reranking
        promotions = [r for r in reranked_results if r["original_rank"] > r["rank"]]
        if promotions:
            print(f"\n  📊 Reranker promotions: {len(promotions)} results moved up")

    print(f"\n{'=' * 90}")
    print("Done. Reranking typically surfaces the most relevant chunks to the top.")
    print("=" * 90)


if __name__ == "__main__":
    main()
