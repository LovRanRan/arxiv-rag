"""BM25 sparse retriever for keyword-based search.

Complements dense vector retrieval by catching exact keyword
matches that semantic embeddings may miss (e.g., model names,
acronyms, specific technical terms like "BLEU score").
"""

import json
import re
from pathlib import Path

import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from configs.settings import PROCESSED_DATA_DIR


class BM25Retriever:
    """BM25-based sparse retriever over chunk texts.

    Tokenizes chunk texts and builds a BM25 index for keyword matching.
    Designed to work alongside FAISSVectorStore for hybrid retrieval.

    Usage:
        retriever = BM25Retriever()
        retriever.build_index(chunks_data)
        results = retriever.query("What is REALM?", top_k=10)
    """

    def __init__(self):
        """Initialize an empty BM25 retriever."""
        self.bm25: BM25Okapi | None = None
        self.chunks: list[dict] = []
        self.tokenized_corpus: list[list[str]] = []

    @property
    def size(self) -> int:
        """Number of documents in the index."""
        return len(self.chunks)

    def build_index(self, chunks: list[dict]) -> None:
        """Build BM25 index from chunk data.

        Args:
            chunks: List of chunk dicts (as loaded from chunks.json or
                from FAISSVectorStore.chunks).
        """
        self.chunks = chunks
        self.tokenized_corpus = [self._tokenize(chunk["text"]) for chunk in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info(f"Built BM25 index over {len(chunks)} chunks")

    def query(self, query_text: str, top_k: int = 20) -> list[dict]:
        """Search for chunks matching the query by keyword relevance.

        Args:
            query_text: Natural language query string.
            top_k: Number of top results to return.

        Returns:
            List of dicts with keys: chunk, metadata, score, rank.
            Sorted by descending BM25 score.
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built. Call build_index() first.")

        tokenized_query = self._tokenize(query_text)
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] <= 0:
                break  # No more relevant results

            chunk = self.chunks[idx]
            results.append({
                "chunk": chunk,
                "metadata": {
                    "chunk_id": chunk.get("chunk_id", ""),
                    "paper_title": chunk.get("paper_title", ""),
                    "section_heading": chunk.get("section_heading", ""),
                    "page_numbers": chunk.get("page_numbers", []),
                    "paper_path": chunk.get("paper_path", ""),
                },
                "score": float(scores[idx]),
                "rank": rank + 1,
            })

        return results

    def load_from_chunks_json(self, path: str | Path = None) -> None:
        """Load chunks from JSON and build index.

        Args:
            path: Path to chunks.json. Defaults to data/processed/chunks.json.
        """
        chunks_path = Path(path or PROCESSED_DATA_DIR / "chunks.json")
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

        chunks = json.loads(chunks_path.read_text())
        self.build_index(chunks)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple whitespace + punctuation tokenizer with lowercasing.

        Keeps alphanumeric tokens, removes stopwords-like very short tokens.
        Good enough for BM25 — no need for heavy NLP tokenization.
        """
        text = text.lower()
        tokens = re.findall(r"\b[a-z0-9][\w\-]*\b", text)
        # Filter out single-character tokens except meaningful ones
        tokens = [t for t in tokens if len(t) > 1]
        return tokens
