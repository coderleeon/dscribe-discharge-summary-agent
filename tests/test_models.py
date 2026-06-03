"""Tests for Pydantic models."""

from __future__ import annotations

import pytest

from dscribe.models import (
    ClinicianFlag,
    Conflict,
    Diagnosis,
    DischargeSummary,
    ExtractedDocument,
    ExtractedPage,
    Fact,
    Medication,
    MedicationChange,
    PatientDemographics,
    PendingResult,
    Procedure,
    TraceStep,
)


class TestFact:
    def test_valid_fact(self) -> None:
        fact = Fact(
            value="DKA",
            source_document="Discharge Note",
            page_number=4,
            evidence_snippet="Diagnosis: DKA",
            confidence=1.0,
        )
        assert fact.value == "DKA"
        assert fact.confidence == 1.0

    def test_confidence_bounds(self) -> None:
        with pytest.raises(Exception):
            Fact(
                value="x",
                source_document="doc",
                page_number=1,
                evidence_snippet="x",
                confidence=1.5,  # Invalid
            )

    def test_zero_confidence(self) -> None:
        fact = Fact(
            value="x",
            source_document="doc",
            page_number=1,
            evidence_snippet="x",
            confidence=0.0,
        )
        assert fact.confidence == 0.0


class TestExtractedPage:
    def test_word_count(self, sample_extracted_page) -> None:
        assert sample_extracted_page.word_count > 0

    def test_empty_page_word_count(self) -> None:
        page = ExtractedPage(
            page_number=1,
            text="",
            confidence=0.0,
            extraction_method="failed",
        )
        assert page.word_count == 0


class TestExtractedDocument:
    def test_full_text(self, sample_extracted_doc) -> None:
        full = sample_extracted_doc.full_text
        assert "[PAGE 1]" in full
        assert "John Doe" in full

    def test_has_content(self, sample_extracted_doc) -> None:
        assert sample_extracted_doc.has_content

    def test_empty_doc_no_content(self) -> None:
        doc = ExtractedDocument(
            document_name="empty.pdf",
            document_path="/tmp/empty.pdf",
            document_type="unknown",
            pages=[],
            extraction_method="failed",
            extraction_confidence=0.0,
            total_pages=0,
            extracted_pages=0,
        )
        assert not doc.has_content


class TestDiagnosis:
    def test_principal(self, sample_diagnosis) -> None:
        assert sample_diagnosis.diagnosis_type == "principal"

    def test_invalid_type(self, sample_fact) -> None:
        with pytest.raises(Exception):
            Diagnosis(
                name="Test",
                diagnosis_type="invalid",  # type: ignore[arg-type]
                fact=sample_fact,
            )


class TestMedicationChange:
    def test_added_medication(self) -> None:
        fact = Fact(
            value="Insulin",
            source_document="Discharge Note",
            page_number=3,
            evidence_snippet="Added: Insulin Glargine",
            confidence=0.9,
        )
        change = MedicationChange(
            medication_name="Insulin Glargine",
            change_type="added",
            discharge_value="Insulin Glargine 20 units",
            requires_reconciliation=True,
            flag_message="MEDICATION RECONCILIATION REQUIRED",
            evidence=fact,
        )
        assert change.requires_reconciliation
        assert change.documented_reason is None


class TestClinicianFlag:
    def test_flag_creation(self) -> None:
        flag = ClinicianFlag(
            flag_type="missing_data",
            severity="critical",
            description="Principal diagnosis missing",
            related_section="Principal Diagnosis",
            action_required="Clinician must provide principal diagnosis",
        )
        assert flag.severity == "critical"
        assert flag.flag_id  # Auto-generated UUID


class TestConflict:
    def test_conflict_defaults(self, sample_fact) -> None:
        conflict = Conflict(
            conflict_type="diagnosis",
            description="Conflicting diagnoses",
            source_1=sample_fact,
            source_2=sample_fact,
        )
        assert "CLINICIAN REVIEW REQUIRED" in conflict.resolution
        assert conflict.conflict_id  # Auto-generated


class TestPatientDemographics:
    def test_missing_fields(self) -> None:
        demo = PatientDemographics()
        missing = demo.missing_fields()
        assert "patient_name" in missing
        assert "date_of_birth" in missing

    def test_partial_demographics(self, sample_demographics) -> None:
        missing = sample_demographics.missing_fields()
        assert "patient_name" not in missing
        assert "date_of_birth" not in missing


class TestDischargeSummary:
    def test_draft_flag(self) -> None:
        summary = DischargeSummary(patient_id="test_001")
        assert summary.is_draft
        assert "DRAFT" in summary.DRAFT_NOTICE

    def test_missing_mandatory_sections(self) -> None:
        summary = DischargeSummary(patient_id="test_001")
        missing = summary.missing_mandatory_sections
        assert "demographics" in missing
        assert "principal_diagnosis" in missing
        assert "hospital_course" in missing

    def test_no_critical_flags_empty(self) -> None:
        summary = DischargeSummary(patient_id="test_001")
        assert not summary.has_critical_flags

    def test_has_critical_flags(self) -> None:
        flag = ClinicianFlag(
            flag_type="missing_data",
            severity="critical",
            description="Critical missing data",
            related_section="Demographics",
            action_required="Review required",
        )
        summary = DischargeSummary(patient_id="test_001", clinician_flags=[flag])
        assert summary.has_critical_flags


class TestTraceStep:
    def test_trace_step_creation(self) -> None:
        step = TraceStep(
            step_number=1,
            reasoning="Need to read PDFs first",
            selected_tool="read_pdfs",
            tool_input={},
            result="3 documents extracted",
            state_update="extracted_documents populated",
            next_decision="extract_diagnoses",
        )
        assert step.step_number == 1
        assert step.timestamp  # Auto-generated


class TestPendingResult:
    def test_pending_result(self, sample_fact) -> None:
        pr = PendingResult(
            result_type="culture",
            description="Blood culture sensitivity",
            fact=sample_fact,
        )
        assert pr.result_type == "culture"
        assert pr.expected_date is None
