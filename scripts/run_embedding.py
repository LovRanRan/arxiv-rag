"""Run the embedding pipeline: load chunks → embed → store in FAISS.

Usage:
    python scripts/run_embedding.py

Requires:
    - OPENAI_API_KEY set in .env
    - data/processed/chunks.json from run_ingestion.py
"""

import json
import sys
from pathlib import Path

from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import PROCESSED_DATA_DIR, settings
from src.ingestion.chunker import Chunk
from src.retrieval.embedder import EmbeddingPipeline
from src.retrieval.vector_store import FAISSVectorStore


def main():
    """Run embedding pipeline."""
    # Load chunks from ingestion output
    chunks_path = PROCESSED_DATA_DIR / "chunks.json"
    if not chunks_path.exists():
        logger.error(f"No chunks found at {chunks_path}. Run run_ingestion.py first.")
        sys.exit(1)

    chunks_data = json.loads(chunks_path.read_text())
    logger.info(f"Loaded {len(chunks_data)} chunks from {chunks_path}")

    # Reconstruct Chunk objects
    chunks = []
    for d in chunks_data:
        chunk = Chunk(
            chunk_id=d["chunk_id"],
            text=d["text"],
            token_count=d["token_count"],
            metadata=d.get("metadata", {}),
            paper_title=d.get("paper_title", ""),
            paper_path=d.get("paper_path", ""),
            section_heading=d.get("section_heading", ""),
            page_numbers=d.get("page_numbers", []),
            chunk_index=d.get("chunk_index", 0),
        )
        chunks.append(chunk)

    # Extract texts for embedding
    texts = [chunk.text for chunk in chunks]

    # Run embedding pipeline
    embedder = EmbeddingPipeline(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
    )
    embeddings = embedder.embed_texts(texts)

    # Store in FAISS
    store = FAISSVectorStore(dimensions=settings.embedding_dimensions)
    store.add(chunks, embeddings)
    store.save()

    # Print summary
    print("\n" + "=" * 60)
    print("EMBEDDING SUMMARY")
    print("=" * 60)
    print(f"Chunks embedded:   {len(chunks)}")
    print(f"Embedding model:   {settings.embedding_model}")
    print(f"Dimensions:        {settings.embedding_dimensions}")
    print(f"Vector store size: {store.size}")
    print(f"Index saved to:    {settings.faiss_index_path}")

    # Quick sanity check: query with the first chunk's text
    logger.info("Running sanity check: querying with first chunk...")
    query_vec = embedder.embed_single(chunks[0].text[:200])
    results = store.query(query_vec, top_k=3)

    print(f"\nSanity check — top 3 results for first chunk query:")
    for r in results:
        print(f"  #{r['rank']} (score: {r['score']:.4f}) "
              f"[{r['metadata']['section_heading']}] "
              f"{r['metadata']['paper_title'][:50]}...")


if __name__ == "__main__":
    main()
