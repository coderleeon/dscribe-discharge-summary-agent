"""
PDF Reader Tool – Extracts text from patient note PDFs.

Strategy:
1. Try pypdf (fast, handles text-based PDFs).
2. If a page has < MIN_TEXT_CHARS characters, treat it as scanned.
3. For scanned pages: render with PyMuPDF → send to vision LLM for OCR.
4. Google provider: upload entire PDF for batch OCR via Gemini Files API.
5. On any failure: log error, record failed page, never crash.
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import pypdf
import structlog

from dscribe.config import settings
from dscribe.llm_client import get_llm_client, llm_ocr_image
from dscribe.models import ExtractedDocument, ExtractedPage

log = structlog.get_logger(__name__)

MIN_TEXT_CHARS = 30  # Below this, assume scanned page
OCR_DPI = 200        # Resolution for rendering pages as images


def _classify_document_type(filename: str) -> str:
    """Heuristically classify document type from filename."""
    name = filename.lower()
    if any(k in name for k in ("admit", "admission", "admit_note")):
        return "admission_note"
    if any(k in name for k in ("progress", "daily", "soap")):
        return "progress_note"
    if any(k in name for k in ("discharge", "dc_note", "dc note")):
        return "discharge_note"
    if any(k in name for k in ("lab", "result", "labs", "cbc", "cmp")):
        return "lab_results"
    if any(k in name for k in ("med", "medication", "pharmacy", "rx")):
        return "medication_record"
    if any(k in name for k in ("imaging", "radiology", "xray", "ct ", "mri")):
        return "imaging_report"
    return "unknown"


def _render_page_as_png(pdf_path: str, page_index: int) -> bytes:
    """Render a PDF page to PNG bytes using PyMuPDF."""
    doc = fitz.open(pdf_path)
    page = doc[page_index]
    mat = fitz.Matrix(OCR_DPI / 72, OCR_DPI / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes


def _ocr_page_vision(pdf_path: str, page_index: int, page_num: int) -> ExtractedPage:
    """OCR a single page using the vision LLM."""
    try:
        img_bytes = _render_page_as_png(pdf_path, page_index)
        text = llm_ocr_image(
            img_bytes,
            prompt=(
                "Extract ALL text from this medical document page exactly as printed. "
                "Preserve all headings, labels, dates, values, and table structure. "
                "Do NOT add or infer anything not visible. Output plain text only."
            ),
        )
        # Strip markdown fences if present
        text = text.strip()
        fence_match = re.search(r"^```(?:text|markdown)?\s*(.*?)\s*```$", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

        return ExtractedPage(
            page_number=page_num,
            text=text,
            confidence=0.85,
            extraction_method="ocr_vision_llm",
        )
    except Exception as exc:  # noqa: BLE001
        log.error("ocr_page_failed", page=page_num, error=str(exc))
        return ExtractedPage(
            page_number=page_num,
            text="",
            confidence=0.0,
            extraction_method="failed",
        )


def _ocr_full_pdf_google(pdf_path: str) -> Optional[list[ExtractedPage]]:
    """
    Upload the entire PDF to Gemini and extract text for all pages at once.
    Returns None if Gemini file upload is unavailable or fails.
    """
    client = get_llm_client()
    if not hasattr(client, "ocr_pdf_file"):
        return None
    try:
        log.info("gemini_pdf_upload_start", path=pdf_path)
        raw_text = client.ocr_pdf_file(pdf_path)
        if not raw_text:
            return None

        # Parse "PAGE N" markers from the response
        pages: list[ExtractedPage] = []
        segments = re.split(r"\[PAGE\s+(\d+)\]", raw_text, flags=re.IGNORECASE)

        # segments[0] is text before first PAGE marker (usually empty)
        i = 1
        while i + 1 < len(segments):
            page_num = int(segments[i])
            page_text = segments[i + 1].strip()
            pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text=page_text,
                    confidence=0.90,
                    extraction_method="ocr_vision_llm",
                )
            )
            i += 2

        log.info("gemini_pdf_upload_done", pages_parsed=len(pages))
        return pages if pages else None
    except Exception as exc:  # noqa: BLE001
        log.error("gemini_pdf_upload_failed", error=str(exc))
        return None


def read_pdf(pdf_path: str) -> ExtractedDocument:
    """
    Read and extract text from a single PDF file.

    Returns an ExtractedDocument with one ExtractedPage per PDF page.
    Never raises – all errors are recorded in extraction_errors.
    """
    path = Path(pdf_path)
    doc_name = path.name
    doc_type = _classify_document_type(doc_name)
    errors: list[str] = []

    log.info("pdf_read_start", path=pdf_path, doc_type=doc_type)

    # ── Step 1: try pypdf text extraction ─────────────────────────────
    try:
        reader = pypdf.PdfReader(pdf_path)
        total_pages = len(reader.pages)
    except Exception as exc:  # noqa: BLE001
        err = f"Failed to open PDF {doc_name}: {exc}"
        log.error("pdf_open_failed", error=err)
        return ExtractedDocument(
            document_name=doc_name,
            document_path=pdf_path,
            document_type=doc_type,
            pages=[],
            extraction_method="failed",
            extraction_confidence=0.0,
            total_pages=0,
            extracted_pages=0,
            extraction_errors=[err],
        )

    # Check how much text pypdf can extract
    text_pages: list[ExtractedPage] = []
    scanned_indices: list[int] = []

    for i, page in enumerate(reader.pages):
        page_num = i + 1
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            text = ""
            errors.append(f"pypdf extract_text failed page {page_num}: {exc}")

        if len(text.strip()) >= MIN_TEXT_CHARS:
            text_pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text=text.strip(),
                    confidence=1.0,
                    extraction_method="text",
                )
            )
        else:
            scanned_indices.append(i)

    # ── Step 2: handle scanned pages ─────────────────────────────────
    ocr_pages: list[ExtractedPage] = []

    if scanned_indices:
        log.info(
            "scanned_pages_detected",
            count=len(scanned_indices),
            doc=doc_name,
        )

        # Prefer batch Gemini upload for full-document OCR
        if settings.llm_provider == "google" and not text_pages:
            gemini_pages = _ocr_full_pdf_google(pdf_path)
            if gemini_pages:
                # Merge: keep text-extracted pages, add OCR'd ones
                text_page_nums = {p.page_number for p in text_pages}
                for gp in gemini_pages:
                    if gp.page_number not in text_page_nums:
                        ocr_pages.append(gp)
                log.info(
                    "gemini_batch_ocr_success",
                    ocr_pages=len(ocr_pages),
                )
            else:
                # Fall back to page-by-page
                for idx in scanned_indices:
                    ocr_pages.append(_ocr_page_vision(pdf_path, idx, idx + 1))
        else:
            # Page-by-page vision OCR (OpenAI / Anthropic / Google page-by-page)
            for idx in scanned_indices:
                page_result = _ocr_page_vision(pdf_path, idx, idx + 1)
                ocr_pages.append(page_result)

    # ── Step 3: merge and sort all pages ──────────────────────────────
    all_pages = sorted(text_pages + ocr_pages, key=lambda p: p.page_number)

    successful = [p for p in all_pages if p.extraction_method != "failed"]
    failed = [p for p in all_pages if p.extraction_method == "failed"]
    for fp in failed:
        errors.append(f"Page {fp.page_number} extraction failed")

    # Compute overall confidence
    if successful:
        avg_conf = sum(p.confidence for p in successful) / len(successful)
    else:
        avg_conf = 0.0

    method = "text" if not scanned_indices else "text+ocr_vision_llm"
    if not text_pages and not ocr_pages:
        method = "failed"

    doc = ExtractedDocument(
        document_name=doc_name,
        document_path=pdf_path,
        document_type=doc_type,
        pages=all_pages,
        extraction_method=method,
        extraction_confidence=avg_conf,
        total_pages=total_pages,
        extracted_pages=len(successful),
        extraction_errors=errors,
    )

    log.info(
        "pdf_read_done",
        doc=doc_name,
        total=total_pages,
        extracted=len(successful),
        failed=len(failed),
        method=method,
    )
    return doc


def read_all_pdfs(pdf_paths: list[str]) -> list[ExtractedDocument]:
    """Read all patient PDFs, returning one ExtractedDocument per file."""
    docs: list[ExtractedDocument] = []
    for path in pdf_paths:
        doc = read_pdf(path)
        docs.append(doc)
    return docs
