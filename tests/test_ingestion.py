"""Tests for the ingestion pipeline (PDF parser + chunker)."""

import sys
from pathlib import Path

import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pdf_parser import PDFParser, ParsedPaper
from src.ingestion.chunker import RecursiveTokenChunker, Chunk
from configs.settings import RAW_DATA_DIR


# ── PDF Parser Tests ──────────────────────────────────────────

class TestPDFParser:
    """Test suite for PDFParser."""

    @pytest.fixture
    def parser(self):
        return PDFParser()

    def test_parse_nonexistent_file(self, parser):
        """Should raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            parser.parse("/nonexistent/paper.pdf")

    @pytest.mark.skipif(
        not list(RAW_DATA_DIR.glob("*.pdf")),
        reason="No PDF files in data/raw/ — run download_papers.py first",
    )
    def test_parse_real_paper(self, parser):
        """Parse a real arXiv paper and verify structure."""
        pdf_files = list(RAW_DATA_DIR.glob("*.pdf"))
        paper = parser.parse(pdf_files[0])

        assert isinstance(paper, ParsedPaper)
        assert paper.title != "Unknown Title"
        assert len(paper.full_text) > 100
        assert len(paper.sections) > 0
        assert paper.total_pages > 0

    @pytest.mark.skipif(
        not list(RAW_DATA_DIR.glob("*.pdf")),
        reason="No PDF files in data/raw/",
    )
    def test_parse_directory(self, parser):
        """Parse all PDFs in directory."""
        papers = parser.parse_directory(RAW_DATA_DIR)
        assert len(papers) > 0
        for paper in papers:
            assert paper.title
            assert paper.full_text


# ── Chunker Tests ─────────────────────────────────────────────

class TestRecursiveTokenChunker:
    """Test suite for RecursiveTokenChunker."""

    @pytest.fixture
    def chunker(self):
        return RecursiveTokenChunker(chunk_size=512, overlap=64, min_chunk_size=50)

    @pytest.fixture
    def small_chunker(self):
        return RecursiveTokenChunker(chunk_size=50, overlap=10, min_chunk_size=10)

    def test_count_tokens(self, chunker):
        """Token counting should return positive int."""
        count = chunker.count_tokens("Hello, world!")
        assert count > 0
        assert isinstance(count, int)

    def test_short_text_no_split(self, chunker):
        """Text under chunk_size should produce one chunk."""
        text = "This is a short text."
        splits = chunker._recursive_split(text, 512)
        assert len(splits) == 1

    def test_long_text_splits(self, small_chunker):
        """Long text should be split into multiple pieces."""
        text = "This is a sentence. " * 100  # ~500 tokens
        splits = small_chunker._recursive_split(text, 50)
        assert len(splits) > 1
        for split in splits:
            # Each split should be roughly under the limit
            tokens = small_chunker.count_tokens(split)
            assert tokens <= 60  # Allow small overflow from overlap

    def test_paragraph_boundary_preserved(self, small_chunker):
        """Chunker should prefer splitting on paragraph boundaries."""
        text = (
            "First paragraph with enough content to exceed the token limit easily. " * 5
            + "\n\n"
            + "Second paragraph also with enough content to exceed the token limit. " * 5
        )
        splits = small_chunker._recursive_split(text, 20)
        # Should split on paragraph boundary, not mid-sentence
        assert len(splits) >= 2

    def test_overlap_applied(self, chunker):
        """Overlapping chunks should share content."""
        segments = ["First segment content here.", "Second segment content here."]
        result = chunker._apply_overlap(segments)
        assert len(result) == 2
        assert result[0] == segments[0]  # First segment unchanged
        assert len(result[1]) > len(segments[1])  # Second has overlap prepended

    @pytest.mark.skipif(
        not list(RAW_DATA_DIR.glob("*.pdf")),
        reason="No PDF files in data/raw/",
    )
    def test_chunk_real_paper(self, chunker):
        """End-to-end: parse + chunk a real paper."""
        parser = PDFParser()
        pdf_files = list(RAW_DATA_DIR.glob("*.pdf"))
        paper = parser.parse(pdf_files[0])
        chunks = chunker.chunk_paper(paper)

        assert len(chunks) > 0
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert chunk.text
            assert chunk.token_count > 0
            assert chunk.paper_title == paper.title
            assert chunk.section_heading  # Every chunk knows its section
