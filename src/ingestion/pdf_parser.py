"""PDF Parser for arXiv papers.

Extracts structured text from academic PDFs using PyMuPDF (fitz),
with fallback to pdfplumber for complex layouts. Preserves section
structure (titles, abstracts, headings) for downstream chunking.
"""

from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
from loguru import logger


@dataclass
class Section:
    """A structural section extracted from a PDF."""

    heading: str
    content: str
    page_numbers: list[int] = field(default_factory=list)
    level: int = 1  # 1 = top-level, 2 = subsection


@dataclass
class ParsedPaper:
    """Structured representation of an extracted arXiv paper."""

    title: str
    authors: str
    abstract: str
    sections: list[Section]
    full_text: str
    metadata: dict = field(default_factory=dict)
    source_path: str = ""
    total_pages: int = 0

    @property
    def section_titles(self) -> list[str]:
        return [s.heading for s in self.sections]


class PDFParser:
    """Extract structured text from arXiv PDF papers.

    Uses PyMuPDF for fast, high-quality extraction. Detects section
    boundaries using font size heuristics typical of academic papers.

    Usage:
        parser = PDFParser()
        paper = parser.parse("path/to/paper.pdf")
        print(paper.title)
        for section in paper.sections:
            print(f"  {section.heading}: {len(section.content)} chars")
    """

    # Common arXiv section headings for detection
    KNOWN_HEADINGS = {
        "abstract", "introduction", "related work", "background",
        "method", "methods", "methodology", "approach",
        "experiments", "experiment", "experimental setup",
        "results", "evaluation", "discussion",
        "conclusion", "conclusions", "future work",
        "references", "bibliography", "appendix",
        "acknowledgments", "acknowledgements",
    }

    def __init__(self, heading_font_size_threshold: float = 11.0):
        """Initialize parser.

        Args:
            heading_font_size_threshold: Minimum font size to consider
                a line as a potential section heading. Most arXiv papers
                use 10pt body text and 12pt+ headings.
        """
        self.heading_font_size_threshold = heading_font_size_threshold

    def parse(self, pdf_path: str | Path) -> ParsedPaper:
        """Parse a PDF file into structured sections.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            ParsedPaper with extracted title, abstract, sections, and metadata.

        Raises:
            FileNotFoundError: If the PDF file doesn't exist.
            ValueError: If the PDF cannot be parsed.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Parsing PDF: {pdf_path.name}")

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as e:
            raise ValueError(f"Failed to open PDF: {e}") from e

        # Extract blocks with font info from all pages
        all_blocks = []
        full_text_parts = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]

            for block in blocks:
                if block.get("type") != 0:  # Skip non-text blocks (images, etc.)
                    continue

                for line in block.get("lines", []):
                    line_text = ""
                    max_font_size = 0.0
                    is_bold = False

                    for span in line.get("spans", []):
                        line_text += span.get("text", "")
                        font_size = span.get("size", 0)
                        max_font_size = max(max_font_size, font_size)
                        if "bold" in span.get("font", "").lower():
                            is_bold = True

                    line_text = line_text.strip()
                    if not line_text:
                        continue

                    all_blocks.append({
                        "text": line_text,
                        "font_size": max_font_size,
                        "is_bold": is_bold,
                        "page": page_num + 1,
                    })
                    full_text_parts.append(line_text)

        num_pages = len(doc)
        doc.close()

        if not all_blocks:
            raise ValueError(f"No text extracted from: {pdf_path}")

        full_text = "\n".join(full_text_parts)

        # Extract structured components
        title = self._extract_title(all_blocks)
        authors = self._extract_authors(all_blocks)
        abstract = self._extract_abstract(all_blocks, full_text)
        sections = self._extract_sections(all_blocks)

        paper = ParsedPaper(
            title=title,
            authors=authors,
            abstract=abstract,
            sections=sections,
            full_text=full_text,
            metadata={
                "filename": pdf_path.name,
                "num_pages": num_pages,
                "num_sections": len(sections),
                "text_length": len(full_text),
            },
            source_path=str(pdf_path),
            total_pages=max(b["page"] for b in all_blocks),
        )

        logger.info(
            f"Parsed '{title[:60]}...' — {len(sections)} sections, "
            f"{len(full_text)} chars, {paper.total_pages} pages"
        )
        return paper

    def parse_directory(self, dir_path: str | Path) -> list[ParsedPaper]:
        """Parse all PDFs in a directory.

        Args:
            dir_path: Directory containing PDF files.

        Returns:
            List of ParsedPaper objects.
        """
        dir_path = Path(dir_path)
        pdf_files = sorted(dir_path.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDFs in {dir_path}")

        papers = []
        for pdf_file in pdf_files:
            try:
                paper = self.parse(pdf_file)
                papers.append(paper)
            except Exception as e:
                logger.error(f"Failed to parse {pdf_file.name}: {e}")

        logger.info(f"Successfully parsed {len(papers)}/{len(pdf_files)} papers")
        return papers

    def _extract_title(self, blocks: list[dict]) -> str:
        """Extract title — usually the largest font text on page 1."""
        page1_blocks = [b for b in blocks if b["page"] == 1]
        if not page1_blocks:
            return "Unknown Title"

        max_size = max(b["font_size"] for b in page1_blocks)
        title_parts = [
            b["text"] for b in page1_blocks
            if b["font_size"] >= max_size - 0.5 and b["page"] == 1
        ]

        # Title is usually in the first few large-font lines
        title = " ".join(title_parts[:3]).strip()
        return title if title else "Unknown Title"

    def _extract_authors(self, blocks: list[dict]) -> str:
        """Extract author names — typically after the title, before abstract."""
        page1_blocks = [b for b in blocks if b["page"] == 1]
        if not page1_blocks:
            return ""

        max_size = max(b["font_size"] for b in page1_blocks)

        # Find blocks after the title but before "abstract"
        after_title = False
        author_parts = []

        for block in page1_blocks:
            if block["font_size"] >= max_size - 0.5:
                after_title = True
                continue
            if after_title:
                text_lower = block["text"].lower().strip()
                if text_lower.startswith("abstract"):
                    break
                # Author lines are usually medium-sized, contain commas or institutional markers
                if block["font_size"] > 8.0:
                    author_parts.append(block["text"])
                if len(author_parts) > 5:  # Safety limit
                    break

        return " ".join(author_parts).strip()

    def _extract_abstract(self, blocks: list[dict], full_text: str) -> str:
        """Extract abstract section."""
        # Strategy 1: Find explicit "Abstract" heading
        collecting = False
        abstract_parts = []

        for block in blocks:
            text_lower = block["text"].lower().strip()

            if text_lower.startswith("abstract"):
                collecting = True
                # Remove the "Abstract" label itself
                remainder = block["text"].strip()
                if len(remainder) > 10:
                    # "Abstract" and content on the same line
                    abstract_parts.append(remainder.split(None, 1)[-1] if " " in remainder else "")
                continue

            if collecting:
                # Stop at next section heading
                if self._is_heading(block):
                    break
                abstract_parts.append(block["text"])

        abstract = " ".join(abstract_parts).strip()

        # Strategy 2: If no explicit abstract found, use first paragraph after title
        if len(abstract) < 50:
            lines = full_text.split("\n")
            for i, line in enumerate(lines):
                if "abstract" in line.lower():
                    abstract = " ".join(lines[i + 1 : i + 10]).strip()
                    break

        return abstract

    def _extract_sections(self, blocks: list[dict]) -> list[Section]:
        """Extract document sections based on font size and heading detection."""
        sections: list[Section] = []
        current_heading = "Introduction"  # Default if no heading detected
        current_content: list[str] = []
        current_pages: list[int] = []

        # Skip title/author area — start from first detected heading or page 1 body
        started = False

        for block in blocks:
            if self._is_heading(block):
                # Save previous section
                if started and current_content:
                    sections.append(Section(
                        heading=current_heading,
                        content=" ".join(current_content).strip(),
                        page_numbers=sorted(set(current_pages)),
                        level=1,
                    ))

                current_heading = block["text"].strip()
                current_content = []
                current_pages = [block["page"]]
                started = True

            elif started:
                current_content.append(block["text"])
                current_pages.append(block["page"])

        # Don't forget the last section
        if current_content:
            sections.append(Section(
                heading=current_heading,
                content=" ".join(current_content).strip(),
                page_numbers=sorted(set(current_pages)),
                level=1,
            ))

        # Filter out References section content (usually not useful for RAG)
        sections = [
            s for s in sections
            if s.heading.lower().strip() not in {"references", "bibliography"}
        ]

        return sections

    def _is_heading(self, block: dict) -> bool:
        """Determine if a text block is a section heading."""
        text = block["text"].strip()
        text_lower = text.lower()

        # Must be reasonably short (headings are typically < 80 chars)
        if len(text) > 100:
            return False

        # Check if it matches known heading patterns
        # Pattern 1: Known heading text
        for heading in self.KNOWN_HEADINGS:
            if text_lower == heading or text_lower.startswith(heading + " ") or text_lower.startswith(heading + ":"):
                return True

        # Pattern 2: Numbered section (e.g., "1. Introduction", "3.2 Method")
        if len(text) > 2 and text[0].isdigit():
            import re
            if re.match(r"^\d+\.?\d*\.?\s+[A-Z]", text):
                return True

        # Pattern 3: Large/bold font
        if block["font_size"] >= self.heading_font_size_threshold and block["is_bold"]:
            if len(text) < 60:
                return True

        return False
