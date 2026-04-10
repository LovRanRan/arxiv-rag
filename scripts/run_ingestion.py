"""Run the full ingestion pipeline: parse PDFs → chunk → save.

Usage:
    python scripts/run_ingestion.py

Outputs processed chunks as JSON to data/processed/chunks.json
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, settings
from src.ingestion import PDFParser, RecursiveTokenChunker


def main():
    """Run ingestion pipeline."""
    # Initialize components
    parser = PDFParser()
    chunker = RecursiveTokenChunker(
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
        min_chunk_size=settings.min_chunk_size,
    )

    # Parse all PDFs
    papers = parser.parse_directory(RAW_DATA_DIR)
    if not papers:
        logger.error(f"No papers found in {RAW_DATA_DIR}. Run download_papers.py first.")
        sys.exit(1)

    # Chunk all papers
    all_chunks = chunker.chunk_papers(papers)

    # Save chunks to JSON
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / "chunks.json"

    chunks_data = []
    for chunk in all_chunks:
        chunk_dict = asdict(chunk)
        chunks_data.append(chunk_dict)

    output_path.write_text(json.dumps(chunks_data, indent=2, ensure_ascii=False))
    logger.info(f"Saved {len(chunks_data)} chunks to {output_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"Papers parsed:    {len(papers)}")
    print(f"Total chunks:     {len(all_chunks)}")
    avg_tokens = sum(c.token_count for c in all_chunks) // max(len(all_chunks), 1)
    print(f"Avg tokens/chunk: {avg_tokens}")
    print(f"Output:           {output_path}")
    print()

    for paper in papers:
        paper_chunks = [c for c in all_chunks if c.paper_path == paper.source_path]
        print(f"  📄 {paper.title[:55]}...")
        print(f"     Pages: {paper.total_pages} | Sections: {len(paper.sections)} | Chunks: {len(paper_chunks)}")


if __name__ == "__main__":
    main()
