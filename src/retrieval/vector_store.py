"""FAISS vector store for dense retrieval.

Manages a FAISS index for storing and querying chunk embeddings,
with metadata tracking for source attribution and filtering.
Supports save/load for persistence across sessions.
"""

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
from loguru import logger

from configs.settings import settings, PROCESSED_DATA_DIR
from src.ingestion.chunker import Chunk


class FAISSVectorStore:
    """FAISS-based vector store with metadata management.

    Stores embeddings in a FAISS IndexFlatIP (inner product / cosine sim)
    and maintains a parallel metadata list for source attribution.

    Usage:
        store = FAISSVectorStore(dimensions=1536)
        store.add(chunks, embeddings)
        results = store.query(query_vector, top_k=10)
        store.save()

        # Later...
        store = FAISSVectorStore.load()
    """

    def __init__(self, dimensions: int = settings.embedding_dimensions):
        """Initialize an empty vector store.

        Args:
            dimensions: Embedding vector dimensions.
        """
        self.dimensions = dimensions
        # Using IndexFlatIP (inner product) — vectors must be L2-normalized
        # for cosine similarity. Exact search, no approximation.
        self.index = faiss.IndexFlatIP(dimensions)
        self.metadata: list[dict] = []  # Parallel list: metadata[i] corresponds to vector[i]
        self.chunks: list[dict] = []  # Full chunk data for retrieval

    @property
    def size(self) -> int:
        """Number of vectors in the store."""
        return self.index.ntotal

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks and their embeddings to the store.

        Embeddings are L2-normalized before insertion for cosine similarity.

        Args:
            chunks: List of Chunk objects.
            embeddings: numpy array of shape (len(chunks), dimensions).

        Raises:
            ValueError: If chunks and embeddings length mismatch.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                f"length mismatch"
            )

        # L2-normalize for cosine similarity via inner product
        normalized = self._normalize(embeddings)
        self.index.add(normalized)

        # Store metadata for each chunk
        for chunk in chunks:
            self.metadata.append({
                "chunk_id": chunk.chunk_id,
                "paper_title": chunk.paper_title,
                "section_heading": chunk.section_heading,
                "page_numbers": chunk.page_numbers,
                "paper_path": chunk.paper_path,
            })
            self.chunks.append(asdict(chunk))

        logger.info(f"Added {len(chunks)} vectors to store (total: {self.size})")

    def query(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filter_fn: callable = None,
    ) -> list[dict]:
        """Search for similar chunks by vector similarity.

        Args:
            query_vector: Query embedding of shape (dimensions,).
            top_k: Number of top results to return.
            filter_fn: Optional function that takes metadata dict and
                returns True to include the result. Applied post-retrieval.

        Returns:
            List of dicts with keys: chunk, metadata, score, rank.
            Sorted by descending similarity score.
        """
        if self.size == 0:
            logger.warning("Query on empty vector store")
            return []

        # Normalize query vector
        query_normalized = self._normalize(query_vector.reshape(1, -1))

        # Retrieve more than top_k if filtering, to compensate for filtered-out results
        fetch_k = min(top_k * 3, self.size) if filter_fn else min(top_k, self.size)

        scores, indices = self.index.search(query_normalized, fetch_k)
        scores = scores[0]  # Remove batch dimension
        indices = indices[0]

        results = []
        for rank, (idx, score) in enumerate(zip(indices, scores)):
            if idx == -1:  # FAISS returns -1 for padding
                continue

            meta = self.metadata[idx]

            # Apply optional filter
            if filter_fn and not filter_fn(meta):
                continue

            results.append({
                "chunk": self.chunks[idx],
                "metadata": meta,
                "score": float(score),
                "rank": len(results) + 1,
            })

            if len(results) >= top_k:
                break

        return results

    def save(self, directory: str | Path = None) -> None:
        """Save index and metadata to disk.

        Args:
            directory: Output directory. Defaults to settings.faiss_index_path.
        """
        save_dir = Path(directory or settings.faiss_index_path)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        index_path = save_dir / "index.faiss"
        faiss.write_index(self.index, str(index_path))

        # Save metadata
        meta_path = save_dir / "metadata.json"
        meta_path.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2))

        # Save full chunk data
        chunks_path = save_dir / "chunks.json"
        chunks_path.write_text(json.dumps(self.chunks, ensure_ascii=False, indent=2))

        logger.info(f"Saved vector store ({self.size} vectors) to {save_dir}")

    @classmethod
    def load(cls, directory: str | Path = None) -> "FAISSVectorStore":
        """Load a saved vector store from disk.

        Args:
            directory: Directory containing saved index. Defaults to settings.faiss_index_path.

        Returns:
            FAISSVectorStore with loaded data.

        Raises:
            FileNotFoundError: If saved files don't exist.
        """
        load_dir = Path(directory or settings.faiss_index_path)

        index_path = load_dir / "index.faiss"
        meta_path = load_dir / "metadata.json"
        chunks_path = load_dir / "chunks.json"

        if not index_path.exists():
            raise FileNotFoundError(f"No saved index at {index_path}")

        # Load FAISS index
        index = faiss.read_index(str(index_path))

        # Create instance
        store = cls(dimensions=index.d)
        store.index = index

        # Load metadata
        if meta_path.exists():
            store.metadata = json.loads(meta_path.read_text())

        # Load chunks
        if chunks_path.exists():
            store.chunks = json.loads(chunks_path.read_text())

        logger.info(f"Loaded vector store ({store.size} vectors) from {load_dir}")
        return store

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize vectors for cosine similarity via inner product."""
        vectors = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)  # Avoid division by zero
        return vectors / norms
