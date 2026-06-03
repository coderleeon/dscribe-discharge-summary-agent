"""
Test fixtures and shared utilities for Dscribe test suite.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dscribe.models import (
    Diagnosis,
    ExtractedDocument,
    ExtractedPage,
    Fact,
    Medication,
    PatientDemographics,
)


# ─────────────────────────────────────────────────────────────────────────────
# Sample Facts
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_fact() -> Fact:
    return Fact(
        value="Diabetic Ketoacidosis",
        source_document="Discharge Note",
        page_number=4,
        evidence_snippet="Diagnosis: Diabetic Ketoacidosis",
        confidence=1.0,
    )


@pytest.fixture
def sample_diagnosis(sample_fact: Fact) -> Diagnosis:
    return Diagnosis(
        name="Diabetic Ketoacidosis",
        diagnosis_type="principal",
        fact=sample_fact,
        icd_code="E10.10",
    )


@pytest.fixture
def sample_medication_admission() -> Medication:
    return Medication(
        name="Metformin",
        dose="500mg",
        frequency="twice daily",
        route="oral",
        fact=Fact(
            value="Metformin",
            source_document="Admission Note",
            page_number=2,
            evidence_snippet="Medications: Metformin 500mg twice daily",
            confidence=0.95,
        ),
    )


@pytest.fixture
def sample_medication_discharge() -> Medication:
    return Medication(
        name="Insulin Glargine",
        dose="20 units",
        frequency="once daily at bedtime",
        route="subcutaneous",
        fact=Fact(
            value="Insulin Glargine",
            source_document="Discharge Note",
            page_number=6,
            evidence_snippet="Discharge medications: Insulin Glargine 20 units SC QHS",
            confidence=0.95,
        ),
    )


@pytest.fixture
def sample_extracted_page() -> ExtractedPage:
    return ExtractedPage(
        page_number=1,
        text=(
            "PATIENT: John Doe\n"
            "DOB: 01/15/1965\n"
            "MRN: 123456\n"
            "ADMISSION DATE: 2024-01-10\n"
            "DISCHARGE DATE: 2024-01-15\n\n"
            "PRINCIPAL DIAGNOSIS: Type 2 Diabetes Mellitus with Diabetic Ketoacidosis\n"
            "SECONDARY DIAGNOSES:\n"
            "  - Hypertension\n"
            "  - Chronic Kidney Disease Stage 2\n\n"
            "DISCHARGE MEDICATIONS:\n"
            "  - Insulin Glargine 20 units SC QHS (NEW)\n"
            "  - Metformin 500mg PO BID (DISCONTINUED)\n"
            "  - Lisinopril 10mg PO daily (unchanged)\n\n"
            "PENDING: Blood culture sensitivity results pending\n"
            "PENDING: Urine culture – NGTD at time of discharge\n\n"
            "ALLERGIES: Penicillin (rash)\n"
            "DISCHARGE CONDITION: Stable\n"
            "FOLLOW UP: Primary care in 1 week, endocrinology in 2 weeks\n"
        ),
        confidence=1.0,
        extraction_method="text",
    )


@pytest.fixture
def sample_extracted_doc(sample_extracted_page: ExtractedPage) -> ExtractedDocument:
    return ExtractedDocument(
        document_name="discharge_note.pdf",
        document_path="/tmp/discharge_note.pdf",
        document_type="discharge_note",
        pages=[sample_extracted_page],
        extraction_method="text",
        extraction_confidence=1.0,
        total_pages=1,
        extracted_pages=1,
    )


@pytest.fixture
def sample_demographics() -> PatientDemographics:
    def _f(val: str, src: str, page: int, snippet: str) -> Fact:
        return Fact(
            value=val,
            source_document=src,
            page_number=page,
            evidence_snippet=snippet,
            confidence=0.95,
        )

    return PatientDemographics(
        patient_name=_f("John Doe", "admission_note.pdf", 1, "PATIENT: John Doe"),
        date_of_birth=_f("01/15/1965", "admission_note.pdf", 1, "DOB: 01/15/1965"),
        patient_id=_f("123456", "admission_note.pdf", 1, "MRN: 123456"),
        gender=_f("Male", "admission_note.pdf", 1, "Gender: Male"),
    )


@pytest.fixture
def mock_llm_client():
    """Mock LLM client that returns predefined responses."""
    client = MagicMock()
    client.complete.return_value = '{"diagnoses": []}'
    client.complete_json.return_value = {"diagnoses": []}
    client.ocr_image.return_value = "Extracted text from image."
    return client
