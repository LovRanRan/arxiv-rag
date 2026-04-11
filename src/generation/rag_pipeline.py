"""End-to-end RAG pipeline: query → retrieve → rerank → generate → cite.

This is the main orchestrator that ties all components together
into a single callable pipeline.
"""

from loguru import logger

from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CohereReranker
from src.generation.generator import RAGGenerator
from configs.settings import settings


class RAGPipeline:
    """Complete RAG pipeline from query to cited answer.

    Usage:
        pipeline = RAGPipeline.from_saved()
        result = pipeline.query("What is RAG?")
        print(result["answer"])
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: CohereReranker,
        generator: RAGGenerator,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator

    @classmethod
    def from_saved(cls) -> "RAGPipeline":
        """Load all components from saved state."""
        logger.info("Initializing RAG pipeline...")
        retriever = HybridRetriever.from_saved()
        reranker = CohereReranker()
        generator = RAGGenerator()
        return cls(retriever=retriever, reranker=reranker, generator=generator)

    def query(
        self,
        question: str,
        retrieval_top_k: int = 20,
        rerank_top_k: int = 5,
        mode: str = "hybrid",
    ) -> dict:
        """Run the full RAG pipeline.

        Args:
            question: User's natural language question.
            retrieval_top_k: Number of candidates from retrieval.
            rerank_top_k: Number of results after reranking.
            mode: Retrieval mode — "hybrid", "dense_only", or "sparse_only".

        Returns:
            Dict with: answer, sources, retrieval_results, reranked_results,
                model, usage.
        """
        logger.info(f"RAG query: '{question[:60]}...'")

        # Step 1: Retrieve
        retrieval_results = self.retriever.search(
            question, top_k=retrieval_top_k, mode=mode
        )
        logger.info(f"  Retrieved {len(retrieval_results)} candidates")

        # Step 2: Rerank
        reranked_results = self.reranker.rerank(
            question, retrieval_results, top_k=rerank_top_k
        )
        logger.info(f"  Reranked to top {len(reranked_results)}")

        # Step 3: Generate
        generation = self.generator.generate(question, reranked_results)
        logger.info(f"  Generated {len(generation['answer'])} char answer")

        return {
            "question": question,
            "answer": generation["answer"],
            "sources": generation["sources"],
            "retrieval_count": len(retrieval_results),
            "reranked_count": len(reranked_results),
            "reranked_results": reranked_results,
            "model": generation["model"],
            "usage": generation["usage"],
        }
