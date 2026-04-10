"""Hybrid retriever combining dense (FAISS) and sparse (BM25) search.

Uses Reciprocal Rank Fusion (RRF) to merge results from both
retrieval methods, getting the best of semantic understanding
and exact keyword matching.
"""

from loguru import logger
import numpy as np

from configs.settings import settings
from src.retrieval.embedder import EmbeddingPipeline
from src.retrieval.vector_store import FAISSVectorStore
from src.retrieval.bm25_retriever import BM25Retriever


class HybridRetriever:
    """Combines dense and sparse retrieval via Reciprocal Rank Fusion.

    Why hybrid?
    - Dense (FAISS): great at semantic similarity — "machine learning"
      matches "deep neural networks"
    - Sparse (BM25): great at exact matches — "GPT-4" finds "GPT-4"
      even if embeddings don't capture it precisely
    - RRF combines both ranked lists into one, without needing to
      normalize scores across different systems.

    RRF formula: score(d) = sum( 1 / (k + rank_i(d)) ) for each system i
    where k is a constant (default 60) that dampens the effect of high ranks.

    Usage:
        retriever = HybridRetriever.from_saved()
        results = retriever.search("What is retrieval-augmented generation?", top_k=10)
    """

    def __init__(
        self,
        dense_store: FAISSVectorStore,
        sparse_retriever: BM25Retriever,
        embedder: EmbeddingPipeline,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ):
        """Initialize hybrid retriever.

        Args:
            dense_store: FAISS vector store with indexed embeddings.
            sparse_retriever: BM25 retriever with indexed chunks.
            embedder: Embedding pipeline for query vectorization.
            rrf_k: RRF smoothing constant (higher = more uniform weighting).
            dense_weight: Weight multiplier for dense retrieval scores.
            sparse_weight: Weight multiplier for sparse retrieval scores.
        """
        self.dense_store = dense_store
        self.sparse_retriever = sparse_retriever
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    @classmethod
    def from_saved(cls, rrf_k: int = 60) -> "HybridRetriever":
        """Load a hybrid retriever from saved FAISS index and chunks.

        Convenience factory method that loads all components from their
        default saved locations.

        Args:
            rrf_k: RRF smoothing constant.

        Returns:
            Ready-to-use HybridRetriever.
        """
        logger.info("Loading hybrid retriever components...")

        # Load dense store
        dense_store = FAISSVectorStore.load()

        # Build BM25 from the same chunks
        sparse_retriever = BM25Retriever()
        sparse_retriever.build_index(dense_store.chunks)

        # Initialize embedder
        embedder = EmbeddingPipeline()

        return cls(
            dense_store=dense_store,
            sparse_retriever=sparse_retriever,
            embedder=embedder,
            rrf_k=rrf_k,
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        retrieval_k: int = None,
        mode: str = "hybrid",
    ) -> list[dict]:
        """Search for relevant chunks.

        Args:
            query: Natural language query string.
            top_k: Final number of results to return.
            retrieval_k: Number of candidates to fetch from each system
                before fusion. Defaults to top_k * 3.
            mode: "hybrid" (default), "dense_only", or "sparse_only".

        Returns:
            List of result dicts with keys: chunk, metadata, score, rank, sources.
            'sources' indicates which systems contributed ("dense", "sparse", or "both").
        """
        retrieval_k = retrieval_k or top_k * 3

        if mode == "dense_only":
            return self._search_dense(query, top_k)
        elif mode == "sparse_only":
            return self._search_sparse(query, top_k)

        # Hybrid: get results from both systems
        dense_results = self._search_dense(query, retrieval_k)
        sparse_results = self._search_sparse(query, retrieval_k)

        # Fuse with RRF
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)

        # Return top-k
        results = fused[:top_k]
        for i, r in enumerate(results):
            r["rank"] = i + 1

        logger.debug(
            f"Hybrid search: '{query[:50]}...' → "
            f"{len(dense_results)} dense + {len(sparse_results)} sparse → "
            f"{len(results)} fused results"
        )
        return results

    def _search_dense(self, query: str, top_k: int) -> list[dict]:
        """Run dense vector search."""
        query_vector = self.embedder.embed_single(query)
        results = self.dense_store.query(query_vector, top_k=top_k)
        for r in results:
            r["source"] = "dense"
        return results

    def _search_sparse(self, query: str, top_k: int) -> list[dict]:
        """Run BM25 sparse search."""
        results = self.sparse_retriever.query(query, top_k=top_k)
        for r in results:
            r["source"] = "sparse"
        return results

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[dict],
        sparse_results: list[dict],
    ) -> list[dict]:
        """Merge results using Reciprocal Rank Fusion.

        RRF assigns each document a score based on its rank in each list:
            rrf_score(d) = w_dense / (k + rank_dense(d)) + w_sparse / (k + rank_sparse(d))

        Documents appearing in both lists get contributions from both.
        """
        # Build a map: chunk_id → {rrf_score, chunk_data, sources}
        fused: dict[str, dict] = {}

        # Process dense results
        for r in dense_results:
            chunk_id = r["metadata"]["chunk_id"]
            rrf_score = self.dense_weight / (self.rrf_k + r["rank"])

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk": r["chunk"],
                    "metadata": r["metadata"],
                    "rrf_score": 0.0,
                    "dense_score": r["score"],
                    "sparse_score": 0.0,
                    "dense_rank": r["rank"],
                    "sparse_rank": None,
                    "sources": [],
                }

            fused[chunk_id]["rrf_score"] += rrf_score
            fused[chunk_id]["sources"].append("dense")

        # Process sparse results
        for r in sparse_results:
            chunk_id = r["metadata"]["chunk_id"]
            rrf_score = self.sparse_weight / (self.rrf_k + r["rank"])

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk": r["chunk"],
                    "metadata": r["metadata"],
                    "rrf_score": 0.0,
                    "dense_score": 0.0,
                    "sparse_score": r["score"],
                    "dense_rank": None,
                    "sparse_rank": r["rank"],
                    "sources": [],
                }

            fused[chunk_id]["rrf_score"] += rrf_score
            fused[chunk_id]["sources"].append("sparse")
            fused[chunk_id]["sparse_score"] = r["score"]
            fused[chunk_id]["sparse_rank"] = r["rank"]

        # Sort by RRF score
        sorted_results = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)

        # Normalize output format
        results = []
        for item in sorted_results:
            sources = list(set(item["sources"]))
            results.append({
                "chunk": item["chunk"],
                "metadata": item["metadata"],
                "score": item["rrf_score"],
                "dense_score": item["dense_score"],
                "sparse_score": item["sparse_score"],
                "dense_rank": item["dense_rank"],
                "sparse_rank": item["sparse_rank"],
                "sources": "both" if len(sources) > 1 else sources[0],
                "rank": 0,  # Will be set by caller
            })

        return results
