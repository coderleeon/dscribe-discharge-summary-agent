"""Tests for pending results detection tool."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from dscribe.models import ExtractedDocument, ExtractedPage
from dscribe.tools.pending_results import detect_pending_results


def _doc(name: str, text: str, doc_type: str = "discharge_note") -> ExtractedDocument:
    return ExtractedDocument(
        document_name=name,
        document_path=f"/tmp/{name}",
        document_type=doc_type,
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


class TestPendingResultsDetection:
    def test_no_pending_results(self) -> None:
        doc = _doc("note.pdf", "All results finalised. No pending tests.")

        with patch("dscribe.tools.pending_results.llm_complete_json") as mock:
            mock.return_value = {"pending_results": []}
            results, flags = detect_pending_results([doc])

        assert results == []
        assert flags == []

    def test_pending_culture_detected(self) -> None:
        doc = _doc("note.pdf", "Blood culture pending. Urine culture NGTD.")

        mock_response = {
            "pending_results": [
                {
                    "result_type": "culture",
                    "description": "Blood culture sensitivity results",
                    "expected_date": None,
                    "clinical_significance": "Rule out bacteremia",
                    "evidence_snippet": "Blood culture pending",
                    "page_number": 1,
                    "source_document": "note.pdf",
                },
                {
                    "result_type": "culture",
                    "description": "Urine culture – No Growth To Date",
                    "expected_date": None,
                    "clinical_significance": None,
                    "evidence_snippet": "Urine culture NGTD",
                    "page_number": 1,
                    "source_document": "note.pdf",
                },
            ]
        }

        with patch("dscribe.tools.pending_results.llm_complete_json", return_value=mock_response):
            results, flags = detect_pending_results([doc])

        assert len(results) == 2
        assert all(r.result_type == "culture" for r in results)
        # Culture flags should be critical severity
        assert any(f.severity == "critical" for f in flags)

    def test_pending_lab_detected(self) -> None:
        doc = _doc("labs.pdf", "HbA1c result awaiting. CMP results pending.", "lab_results")

        mock_response = {
            "pending_results": [
                {
                    "result_type": "lab",
                    "description": "HbA1c",
                    "expected_date": None,
                    "clinical_significance": None,
                    "evidence_snippet": "HbA1c result awaiting",
                    "page_number": 1,
                    "source_document": "labs.pdf",
                }
            ]
        }

        with patch("dscribe.tools.pending_results.llm_complete_json", return_value=mock_response):
            results, flags = detect_pending_results([doc])

        assert len(results) >= 1
        assert results[0].result_type == "lab"
        # Lab flags should be high severity
        assert any(f.severity == "high" for f in flags)

    def test_deduplication(self) -> None:
        """Same pending result from two chunks should only appear once."""
        doc = _doc("note.pdf", "Blood culture pending.")

        mock_response = {
            "pending_results": [
                {
                    "result_type": "culture",
                    "description": "Blood culture pending",
                    "expected_date": None,
                    "clinical_significance": None,
                    "evidence_snippet": "Blood culture pending",
                    "page_number": 1,
                    "source_document": "note.pdf",
                }
            ]
        }

        # Call twice with same result
        with patch("dscribe.tools.pending_results.llm_complete_json", return_value=mock_response):
            results, flags = detect_pending_results([doc, doc])

        descriptions = [r.description for r in results]
        # Should be deduplicated
        assert len(descriptions) == len(set(descriptions))

    def test_pending_values_never_estimated(self) -> None:
        """Pending results should never have estimated values filled in."""
        doc = _doc("note.pdf", "CBC pending")

        mock_response = {
            "pending_results": [
                {
                    "result_type": "lab",
                    "description": "Complete Blood Count",
                    "expected_date": None,
                    "clinical_significance": None,
                    "evidence_snippet": "CBC pending",
                    "page_number": 1,
                    "source_document": "note.pdf",
                }
            ]
        }

        with patch("dscribe.tools.pending_results.llm_complete_json", return_value=mock_response):
            results, _ = detect_pending_results([doc])

        # Result type should be lab, not a guessed value
        for r in results:
            assert r.description  # Has description
            # The fact value should be the description, not a made-up number
            assert r.fact.value == r.description

    def test_empty_document_skipped(self) -> None:
        """Empty documents should be skipped gracefully."""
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
        results, flags = detect_pending_results([doc])
        assert results == []
        assert flags == []

    def test_llm_failure_handled(self) -> None:
        """LLM failure should not crash the tool."""
        doc = _doc("note.pdf", "Results pending.")

        with patch(
            "dscribe.tools.pending_results.llm_complete_json",
            side_effect=Exception("API error"),
        ):
            results, flags = detect_pending_results([doc])

        assert isinstance(results, list)
        assert isinstance(flags, list)
