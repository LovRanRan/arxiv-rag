"""Recursive token-based chunker with structural boundary preservation.

Splits parsed papers into overlapping chunks sized by token count,
respecting section and paragraph boundaries to preserve context.
Each chunk carries metadata about its origin (paper, section, page).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import tiktoken
from loguru import logger

from .pdf_parser import ParsedPaper, Section


@dataclass
class Chunk:
    """A text chunk with rich metadata for retrieval and citation."""

    chunk_id: str
    text: str
    token_count: int
    metadata: dict = field(default_factory=dict)

    # Source tracking
    paper_title: str = ""
    paper_path: str = ""
    section_heading: str = ""
    page_numbers: list[int] = field(default_factory=list)
    chunk_index: int = 0  # Position within the paper


class RecursiveTokenChunker:
    """Recursive chunker that splits on structural boundaries.

    Splitting hierarchy (tries each level before falling back):
      1. Section boundaries
      2. Paragraph boundaries (double newline)
      3. Sentence boundaries (period + space)
      4. Token-level split (last resort)

    Each chunk includes overlap with the previous chunk to maintain
    context continuity during retrieval.

    Usage:
        chunker = RecursiveTokenChunker(chunk_size=512, overlap=64)
        chunks = chunker.chunk_paper(parsed_paper)
    """

    # Separators in order of preference
    SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 64,
        min_chunk_size: int = 50,
        encoding_name: str = "cl100k_base",
    ):
        """Initialize the chunker.

        Args:
            chunk_size: Target size in tokens for each chunk.
            overlap: Number of overlapping tokens between consecutive chunks.
            min_chunk_size: Minimum chunk size in tokens. Smaller chunks are
                merged with neighbors or discarded.
            encoding_name: Tiktoken encoding (cl100k_base for OpenAI models).
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size
        self.encoder = tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string."""
        return len(self.encoder.encode(text))

    def chunk_paper(self, paper: ParsedPaper) -> list[Chunk]:
        """Chunk a parsed paper into retrieval-ready pieces.

        Strategy:
        - First, chunk each section independently to preserve section context
        - Add paper title + section heading as prefix metadata in each chunk
        - Apply overlap between consecutive chunks within the same section

        Args:
            paper: A ParsedPaper from PDFParser.

        Returns:
            List of Chunk objects with metadata.
        """
        all_chunks: list[Chunk] = []
        chunk_index = 0

        # Also chunk the abstract as its own piece
        if paper.abstract and self.count_tokens(paper.abstract) >= self.min_chunk_size:
            abstract_chunk = Chunk(
                chunk_id=f"{paper.source_path}::abstract::0",
                text=f"[Abstract] {paper.abstract}",
                token_count=self.count_tokens(paper.abstract),
                metadata={
                    "source": "abstract",
                    "paper_filename": paper.metadata.get("filename", ""),
                },
                paper_title=paper.title,
                paper_path=paper.source_path,
                section_heading="Abstract",
                page_numbers=[1],
                chunk_index=chunk_index,
            )
            all_chunks.append(abstract_chunk)
            chunk_index += 1

        # Chunk each section
        for section in paper.sections:
            section_chunks = self._chunk_section(section, paper, chunk_index)
            all_chunks.extend(section_chunks)
            chunk_index += len(section_chunks)

        logger.info(
            f"Chunked '{paper.title[:50]}...' into {len(all_chunks)} chunks "
            f"(avg {sum(c.token_count for c in all_chunks) // max(len(all_chunks), 1)} tokens/chunk)"
        )
        return all_chunks

    def chunk_papers(self, papers: Sequence[ParsedPaper]) -> list[Chunk]:
        """Chunk multiple papers."""
        all_chunks = []
        for paper in papers:
            all_chunks.extend(self.chunk_paper(paper))
        logger.info(f"Total: {len(all_chunks)} chunks from {len(papers)} papers")
        return all_chunks

    def _chunk_section(
        self, section: Section, paper: ParsedPaper, start_index: int
    ) -> list[Chunk]:
        """Chunk a single section with overlap."""
        text = section.content.strip()
        if not text:
            return []

        # Prefix each chunk with section context for better retrieval
        context_prefix = f"[{section.heading}] "
        prefix_tokens = self.count_tokens(context_prefix)
        effective_chunk_size = self.chunk_size - prefix_tokens

        # Recursively split the text
        raw_splits = self._recursive_split(text, effective_chunk_size)

        # Apply overlap between splits
        chunks_with_overlap = self._apply_overlap(raw_splits)

        # Convert to Chunk objects
        chunks = []
        for i, chunk_text in enumerate(chunks_with_overlap):
            token_count = self.count_tokens(chunk_text)
            if token_count < self.min_chunk_size:
                continue  # Skip tiny chunks

            full_text = context_prefix + chunk_text
            chunk = Chunk(
                chunk_id=f"{paper.source_path}::{section.heading}::{i}",
                text=full_text,
                token_count=self.count_tokens(full_text),
                metadata={
                    "source": "section",
                    "paper_filename": paper.metadata.get("filename", ""),
                    "section_index": paper.sections.index(section),
                },
                paper_title=paper.title,
                paper_path=paper.source_path,
                section_heading=section.heading,
                page_numbers=section.page_numbers,
                chunk_index=start_index + i,
            )
            chunks.append(chunk)

        return chunks

    def _recursive_split(self, text: str, max_tokens: int) -> list[str]:
        """Recursively split text respecting structural boundaries.

        Tries separators in order of preference:
        paragraph > newline > sentence > word

        Args:
            text: The text to split.
            max_tokens: Maximum tokens per split.

        Returns:
            List of text segments, each within max_tokens.
        """
        if self.count_tokens(text) <= max_tokens:
            return [text]

        # Try each separator level
        for separator in self.SEPARATORS:
            parts = text.split(separator)
            if len(parts) == 1:
                continue  # This separator didn't help, try next

            # Greedily merge parts into chunks under the token limit
            merged = self._merge_splits(parts, separator, max_tokens)
            if len(merged) > 1 or self.count_tokens(merged[0]) <= max_tokens:
                # Recursively split any segments that are still too large
                result = []
                for segment in merged:
                    if self.count_tokens(segment) > max_tokens:
                        result.extend(self._recursive_split(segment, max_tokens))
                    else:
                        result.append(segment)
                return result

        # Last resort: hard split by tokens
        return self._hard_token_split(text, max_tokens)

    def _merge_splits(
        self, parts: list[str], separator: str, max_tokens: int
    ) -> list[str]:
        """Greedily merge small splits back together up to max_tokens."""
        merged: list[str] = []
        current_parts: list[str] = []
        current_tokens = 0

        for part in parts:
            part_tokens = self.count_tokens(part)

            if current_tokens + part_tokens + (1 if current_parts else 0) <= max_tokens:
                current_parts.append(part)
                current_tokens += part_tokens + (1 if len(current_parts) > 1 else 0)
            else:
                if current_parts:
                    merged.append(separator.join(current_parts))
                current_parts = [part]
                current_tokens = part_tokens

        if current_parts:
            merged.append(separator.join(current_parts))

        return merged

    def _apply_overlap(self, segments: list[str]) -> list[str]:
        """Add overlap from previous chunk to the start of each chunk."""
        if len(segments) <= 1 or self.overlap <= 0:
            return segments

        result = [segments[0]]
        for i in range(1, len(segments)):
            # Get last N tokens from previous segment as overlap
            prev_tokens = self.encoder.encode(segments[i - 1])
            overlap_tokens = prev_tokens[-self.overlap :]
            overlap_text = self.encoder.decode(overlap_tokens)

            result.append(overlap_text.strip() + " " + segments[i])

        return result

    def _hard_token_split(self, text: str, max_tokens: int) -> list[str]:
        """Split text by token count when no structural boundary works."""
        tokens = self.encoder.encode(text)
        segments = []

        for i in range(0, len(tokens), max_tokens):
            segment_tokens = tokens[i : i + max_tokens]
            segments.append(self.encoder.decode(segment_tokens))

        return segments
