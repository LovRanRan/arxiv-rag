"""Cohere Reranker for second-stage result refinement.

Takes the top-N candidates from hybrid retrieval and re-scores
them using a cross-encoder model, dramatically improving precision
at the cost of a small additional API call.

Why reranking matters:
- Bi-encoder (embedding) models are fast but approximate
- Cross-encoder (reranker) models read query + document together,
  capturing fine-grained relevance signals that bi-encoders miss
- Typical improvement: 10-30% lift in precision@5
"""

import cohere
from loguru import logger

from configs.settings import settings


class CohereReranker:
    """Rerank retrieval results using Cohere's cross-encoder model.

    Usage:
        reranker = CohereReranker()
        reranked = reranker.rerank(query, hybrid_results, top_k=5)
    """

    def __init__(
        self,
        model: str = settings.rerank_model,
        api_key: str = settings.cohere_api_key,
    ):
        """Initialize the reranker.

        Args:
            model: Cohere rerank model name.
            api_key: Cohere API key.
        """
        self.client = cohere.Client(api_key=api_key)
        self.model = model

    def rerank(
        self,
        query: str,
        results: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """Rerank retrieval results using Cohere cross-encoder.

        Args:
            query: The original query string.
            results: List of result dicts from HybridRetriever.search(),
                each containing 'chunk' with a 'text' field.
            top_k: Number of top results to return after reranking.

        Returns:
            Reranked list of result dicts, sorted by relevance score.
            Each result gets additional 'rerank_score' and 'original_rank' fields.
        """
        if not results:
            return []

        # Extract texts for reranking
        documents = [r["chunk"]["text"] for r in results]

        try:
            response = self.client.rerank(
                query=query,
                documents=documents,
                model=self.model,
                top_n=min(top_k, len(documents)),
            )
        except Exception as e:
            logger.error(f"Reranking failed: {e}. Returning original order.")
            fallback = []
            for rank, r in enumerate(results[:top_k], 1):
                fallback.append({
                    **r,
                    "rerank_score": r.get("score", 0.0),
                    "original_rank": r.get("rank", rank),
                    "rank": rank,
                })
            return fallback

        # Build reranked results
        reranked = []
        for rank, item in enumerate(response.results, 1):
            original_result = results[item.index]
            reranked.append({
                **original_result,
                "rerank_score": item.relevance_score,
                "original_rank": original_result.get("rank", item.index + 1),
                "rank": rank,
            })

        logger.info(
            f"Reranked {len(documents)} → {len(reranked)} results "
            f"(top score: {reranked[0]['rerank_score']:.4f})"
        )
        return reranked
