"""Tests for conflict detection tool."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from dscribe.models import Conflict, Diagnosis, ExtractedDocument, ExtractedPage, Fact
from dscribe.tools.conflict_detector import detect_conflicts


def _fact(value: str, doc: str, page: int, snippet: str) -> Fact:
    return Fact(
        value=value,
        source_document=doc,
        page_number=page,
        evidence_snippet=snippet,
        confidence=0.9,
    )


def _doc(name: str, text: str) -> ExtractedDocument:
    return ExtractedDocument(
        document_name=name,
        document_path=f"/tmp/{name}",
        document_type="unknown",
        pages=[
            ExtractedPage(
                page_number=1,
                text=text,
                confidence=1.0,
                extraction_method="text",
            )
        ],
        extraction_method="text",
        extraction_confidence=1.0,
        total_pages=1,
        extracted_pages=1,
    )


class TestConflictDetection:
    def test_no_conflicts_single_doc(self) -> None:
        """Single document cannot conflict with itself."""
        doc = _doc("note.pdf", "Principal Diagnosis: DKA")
        with patch("dscribe.tools.conflict_detector.llm_complete_json") as mock_llm:
            mock_llm.return_value = {"conflicts": []}
            conflicts, flags = detect_conflicts([doc])
        assert conflicts == []

    def test_llm_conflict_detected(self) -> None:
        """LLM detects a conflict between two documents."""
        doc1 = _doc("admission_note.pdf", "Diagnosis: Type 1 Diabetes")
        doc2 = _doc("discharge_note.pdf", "Diagnosis: Type 2 Diabetes")

        mock_response = {
            "conflicts": [
                {
                    "conflict_type": "diagnosis",
                    "description": "Different diabetes types in two notes",
                    "fact_1": {
                        "value": "Type 1 Diabetes",
                        "source_document": "admission_note.pdf",
                        "page_number": 1,
                        "evidence_snippet": "Diagnosis: Type 1 Diabetes",
                    },
                    "fact_2": {
                        "value": "Type 2 Diabetes",
                        "source_document": "discharge_note.pdf",
                        "page_number": 1,
                        "evidence_snippet": "Diagnosis: Type 2 Diabetes",
                    },
                }
            ]
        }

        with patch("dscribe.tools.conflict_detector.llm_complete_json", return_value=mock_response):
            conflicts, flags = detect_conflicts([doc1, doc2])

        assert len(conflicts) == 1
        assert conflicts[0].conflict_type == "diagnosis"
        assert "CLINICIAN REVIEW REQUIRED" in conflicts[0].resolution
        assert len(flags) == 1
        assert flags[0].severity == "high"

    def test_duplicate_principal_diagnoses_flagged(self) -> None:
        """Two different principal diagnoses should create a critical conflict."""
        f1 = _fact("DKA", "note1.pdf", 1, "Principal: DKA")
        f2 = _fact("Sepsis", "note2.pdf", 1, "Principal: Sepsis")

        d1 = Diagnosis(name="DKA", diagnosis_type="principal", fact=f1)
        d2 = Diagnosis(name="Sepsis", diagnosis_type="principal", fact=f2)

        with patch("dscribe.tools.conflict_detector.llm_complete_json", return_value={"conflicts": []}):
            conflicts, flags = detect_conflicts([], diagnoses=[d1, d2])

        assert len(conflicts) == 1
        assert conflicts[0].conflict_type == "diagnosis"
        assert any(f.severity == "critical" for f in flags)

    def test_same_principal_diagnoses_no_conflict(self) -> None:
        """Same principal diagnosis in two notes is not a conflict."""
        f1 = _fact("DKA", "note1.pdf", 1, "Principal: DKA")
        f2 = _fact("DKA", "note2.pdf", 2, "Principal Diagnosis: DKA")

        d1 = Diagnosis(name="DKA", diagnosis_type="principal", fact=f1)
        d2 = Diagnosis(name="DKA", diagnosis_type="principal", fact=f2)

        with patch("dscribe.tools.conflict_detector.llm_complete_json", return_value={"conflicts": []}):
            conflicts, flags = detect_conflicts([], diagnoses=[d1, d2])

        # Same name – no conflict
        diag_conflicts = [c for c in conflicts if c.conflict_type == "diagnosis"]
        assert len(diag_conflicts) == 0

    def test_llm_failure_handled_gracefully(self) -> None:
        """If LLM fails, no exception should propagate."""
        doc1 = _doc("a.pdf", "Diagnosis: X")
        doc2 = _doc("b.pdf", "Diagnosis: Y")

        with patch(
            "dscribe.tools.conflict_detector.llm_complete_json",
            side_effect=Exception("LLM timeout"),
        ):
            conflicts, flags = detect_conflicts([doc1, doc2])
        # Should not raise; may return empty
        assert isinstance(conflicts, list)
        assert isinstance(flags, list)

    def test_conflict_never_auto_resolved(self) -> None:
        """All conflicts must say CLINICIAN REVIEW REQUIRED."""
        f1 = _fact("Diagnosis A", "doc1.pdf", 1, "Diagnosis: A")
        f2 = _fact("Diagnosis B", "doc2.pdf", 1, "Diagnosis: B")

        mock_response = {
            "conflicts": [
                {
                    "conflict_type": "diagnosis",
                    "description": "Conflicting diagnoses",
                    "fact_1": {"value": "A", "source_document": "doc1.pdf", "page_number": 1, "evidence_snippet": "Diagnosis: A"},
                    "fact_2": {"value": "B", "source_document": "doc2.pdf", "page_number": 1, "evidence_snippet": "Diagnosis: B"},
                }
            ]
        }
        doc1 = _doc("doc1.pdf", "Diagnosis: A")
        doc2 = _doc("doc2.pdf", "Diagnosis: B")

        with patch("dscribe.tools.conflict_detector.llm_complete_json", return_value=mock_response):
            conflicts, _ = detect_conflicts([doc1, doc2])

        for c in conflicts:
            assert "CLINICIAN REVIEW REQUIRED" in c.resolution
