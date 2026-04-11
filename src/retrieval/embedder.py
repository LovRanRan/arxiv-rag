"""Embedding pipeline using OpenAI text-embedding-3-large.

Converts text chunks into dense vector representations for
semantic similarity search. Supports batch processing with
rate limiting, progress tracking, and error handling.
"""

import time
from collections.abc import Sequence

import numpy as np
from loguru import logger
from openai import OpenAI

from configs.settings import settings


class EmbeddingPipeline:
    """Generate embeddings for text chunks using OpenAI API.

    Features:
    - Batch processing with configurable batch size
    - Automatic retry with exponential backoff
    - Progress tracking via loguru
    - Dimension reduction support (3072 → 1536 → 256)

    Usage:
        embedder = EmbeddingPipeline()
        vectors = embedder.embed_texts(["hello world", "foo bar"])
        # vectors.shape == (2, 1536)
    """

    def __init__(
        self,
        model: str = settings.embedding_model,
        dimensions: int = settings.embedding_dimensions,
        batch_size: int = 100,
        max_retries: int = 3,
    ):
        """Initialize the embedding pipeline.

        Args:
            model: OpenAI embedding model name.
            dimensions: Output embedding dimensions. text-embedding-3-large
                supports 256, 512, 1024, 1536, 3072.
            batch_size: Number of texts to embed per API call (max 2048).
            max_retries: Max retry attempts on API failure.
        """
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = model
        self.dimensions = dimensions
        self.batch_size = min(batch_size, 2048)  # OpenAI limit
        self.max_retries = max_retries

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a list of texts into dense vectors.

        Args:
            texts: List of text strings to embed.

        Returns:
            numpy array of shape (len(texts), dimensions).

        Raises:
            ValueError: If texts is empty.
            RuntimeError: If all retry attempts fail.
        """
        if not texts:
            raise ValueError("No texts provided for embedding")

        all_embeddings: list[list[float]] = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        logger.info(
            f"Embedding {len(texts)} texts in {total_batches} batches "
            f"(model={self.model}, dims={self.dimensions})"
        )

        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i : i + self.batch_size])
            batch_num = i // self.batch_size + 1

            batch_embeddings = self._embed_batch_with_retry(batch, batch_num, total_batches)
            all_embeddings.extend(batch_embeddings)

        result = np.array(all_embeddings, dtype=np.float32)
        logger.info(f"Embedding complete: {result.shape}")
        return result

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text string (convenience method for queries).

        Args:
            text: Text to embed.

        Returns:
            numpy array of shape (dimensions,).
        """
        result = self.embed_texts([text])
        return result[0]

    def _embed_batch_with_retry(
        self, batch: list[str], batch_num: int, total_batches: int
    ) -> list[list[float]]:
        """Embed a single batch with exponential backoff retry.

        Args:
            batch: List of texts in this batch.
            batch_num: Current batch number (for logging).
            total_batches: Total number of batches (for logging).

        Returns:
            List of embedding vectors.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.embeddings.create(
                    input=batch,
                    model=self.model,
                    dimensions=self.dimensions,
                )

                # Sort by index to ensure correct ordering
                embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]

                logger.info(
                    f"  Batch {batch_num}/{total_batches}: "
                    f"{len(batch)} texts embedded "
                    f"(tokens used: {response.usage.total_tokens})"
                )
                return embeddings

            except Exception as e:
                wait_time = 2 ** attempt  # 2s, 4s, 8s
                logger.warning(
                    f"  Batch {batch_num} attempt {attempt}/{self.max_retries} "
                    f"failed: {e}. Retrying in {wait_time}s..."
                )
                if attempt == self.max_retries:
                    raise RuntimeError(
                        f"Failed to embed batch {batch_num} after {self.max_retries} attempts: {e}"
                    ) from e
                time.sleep(wait_time)

        # Should never reach here, but satisfy type checker
        raise RuntimeError("Unexpected error in embedding retry loop")
