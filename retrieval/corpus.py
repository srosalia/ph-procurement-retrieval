"""Corpus loader extracting 1-based physical PDF pages matching baseline_bm25.py."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
from pypdf import PdfReader

SOURCE_FILES: Dict[str, str] = {
    "gppb_pbd_2025_004": "gppb_pbd_bac-gds-2025-004-epa.pdf",
    "gppb_sbb1_2025_004": "gppb_sbb1_2024-01.pdf",
    "gppb_sbb2_2025_004": "gppb_sbb2_2024-02.pdf",
    "gppb_sbb1_2025_002": "gppb_sbb1_catering_2024-01.pdf",
}


@dataclass(frozen=True)
class PageRecord:
    source_id: str
    page: int  # 1-based physical PDF page number
    text: str


def load_corpus_pages(corpus_dir: Path, *, trace=None) -> List[PageRecord]:
    """Load all physical PDF pages in deterministic SOURCE_FILES order."""
    pages: List[PageRecord] = []
    for number, (source_id, filename) in enumerate(SOURCE_FILES.items(), 1):
        if trace:
            trace.emit("extract", source_number=number)
        pdf_path = corpus_dir / filename
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing corpus PDF: {pdf_path}")
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            pages.append(PageRecord(source_id=source_id, page=page_num, text=page.extract_text() or ""))
        if trace:
            trace.emit("source_extracted", source_number=number, pages=len(pages))
    return pages
