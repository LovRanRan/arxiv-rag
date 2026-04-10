"""Download sample arXiv papers for testing the RAG pipeline.

Usage:
    python scripts/download_papers.py

Downloads 5 landmark AI/LLM papers as test data.
"""

import sys
from pathlib import Path

import httpx
from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import RAW_DATA_DIR

# Sample papers: landmark papers on RAG, agents, and LLMs
PAPERS = [
    {
        "arxiv_id": "2005.11401",
        "title": "RAG - Retrieval-Augmented Generation for Knowledge-Intensive NLP",
        "url": "https://arxiv.org/pdf/2005.11401",
    },
    {
        "arxiv_id": "2312.10997",
        "title": "Retrieval-Augmented Generation for Large Language Models - A Survey",
        "url": "https://arxiv.org/pdf/2312.10997",
    },
    {
        "arxiv_id": "2210.03629",
        "title": "ReAct - Synergizing Reasoning and Acting in Language Models",
        "url": "https://arxiv.org/pdf/2210.03629",
    },
    {
        "arxiv_id": "2310.06825",
        "title": "Self-RAG - Learning to Retrieve Generate and Critique through Self-Reflection",
        "url": "https://arxiv.org/pdf/2310.06825",
    },
    {
        "arxiv_id": "2404.10981",
        "title": "Adaptive-RAG - Learning to Adapt Retrieval-Augmented LLMs through Question Complexity",
        "url": "https://arxiv.org/pdf/2404.10981",
    },
]


def download_papers(output_dir: Path = RAW_DATA_DIR) -> list[Path]:
    """Download papers to the data/raw directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []

    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        for paper in PAPERS:
            filename = f"{paper['arxiv_id'].replace('/', '_')}.pdf"
            filepath = output_dir / filename

            if filepath.exists():
                logger.info(f"Already exists: {filename}")
                downloaded.append(filepath)
                continue

            logger.info(f"Downloading: {paper['title'][:60]}...")
            try:
                response = client.get(paper["url"])
                response.raise_for_status()
                filepath.write_bytes(response.content)
                downloaded.append(filepath)
                logger.info(f"  ✓ Saved: {filename} ({len(response.content) / 1024:.0f} KB)")
            except Exception as e:
                logger.error(f"  ✗ Failed: {paper['title'][:40]}... — {e}")

    logger.info(f"Downloaded {len(downloaded)}/{len(PAPERS)} papers to {output_dir}")
    return downloaded


if __name__ == "__main__":
    download_papers()
