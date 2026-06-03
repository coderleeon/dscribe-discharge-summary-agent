"""Tests for the LangGraph agent loop."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from dscribe.models import (
    ClinicianFlag,
    Diagnosis,
    DischargeSummary,
    ExtractedDocument,
    ExtractedPage,
    Fact,
    Medication,
)
from dscribe.state import AgentState, initial_state


# ─────────────────────────────────────────────────────────────────────────────
# Helper factories
# ─────────────────────────────────────────────────────────────────────────────


def _make_doc(name: str = "test_note.pdf") -> ExtractedDocument:
    return ExtractedDocument(
        document_name=name,
        document_path=f"/tmp/{name}",
        document_type="discharge_note",
        pages=[
            ExtractedPage(
                page_number=1,
                text=(
                    "Patient: Test Patient\n"
                    "DOB: 1970-01-01\n"
                    "Admission: 2024-01-01\n"
                    "Discharge: 2024-01-07\n"
                    "Principal Diagnosis: Pneumonia\n"
                    "Discharge Condition: Stable\n"
                    "Allergies: Penicillin\n"
                    "Follow up: GP in 1 week\n"
                    "Pending: Sputum culture\n"
                    "Discharge Medications: Amoxicillin 500mg TID"
                ),
                confidence=1.0,
                extraction_method="text",
            )
        ],
        extraction_method="text",
        extraction_confidence=1.0,
        total_pages=1,
        extracted_pages=1,
    )


def _fact(val: str, doc: str = "test.pdf", page: int = 1) -> Fact:
    return Fact(
        value=val,
        source_document=doc,
        page_number=page,
        evidence_snippet=val,
        confidence=0.9,
    )


class TestInitialState:
    def test_initial_state_defaults(self) -> None:
        state = initial_state("patient_1", ["/tmp/a.pdf"])
        assert state["patient_id"] == "patient_1"
        assert state["pdf_paths"] == ["/tmp/a.pdf"]
        assert state["iteration_count"] == 0
        assert state["next_action"] == "read_pdfs"
        assert state["diagnoses"] == []
        assert state["clinician_flags"] == []
        assert state["discharge_summary"] is None

    def test_completed_steps_empty(self) -> None:
        state = initial_state("p1", [])
        assert state["completed_steps"] == []


class TestPlannerNode:
    def test_planner_returns_valid_action(self) -> None:
        """Planner should return a known action name."""
        from dscribe.agent.planner import run_planner, AVAILABLE_ACTIONS

        state = initial_state("p1", ["/tmp/a.pdf"])

        mock_response = {
            "action": "read_pdfs",
            "reasoning": "PDFs not read yet",
            "next_decision": "extract_diagnoses",
        }
        with patch("dscribe.agent.planner.llm_complete_json", return_value=mock_response):
            result = run_planner(state)

        assert result["next_action"] == "read_pdfs"
        assert result["iteration_count"] == 1
        assert len(result["trace"]) == 1

    def test_planner_fallback_on_unknown_action(self) -> None:
        """Unknown action from LLM should trigger fallback."""
        from dscribe.agent.planner import run_planner

        state = initial_state("p1", ["/tmp/a.pdf"])
        mock_response = {"action": "invalid_action", "reasoning": "bad", "next_decision": ""}

        with patch("dscribe.agent.planner.llm_complete_json", return_value=mock_response):
            result = run_planner(state)

        from dscribe.agent.planner import AVAILABLE_ACTIONS
        assert result["next_action"] in AVAILABLE_ACTIONS

    def test_planner_fallback_on_llm_error(self) -> None:
        """LLM failure should fall back gracefully."""
        from dscribe.agent.planner import run_planner

        state = initial_state("p1", ["/tmp/a.pdf"])

        with patch(
            "dscribe.agent.planner.llm_complete_json",
            side_effect=Exception("LLM unavailable"),
        ):
            result = run_planner(state)

        from dscribe.agent.planner import AVAILABLE_ACTIONS
        assert result["next_action"] in AVAILABLE_ACTIONS


class TestNodes:
    def test_read_pdfs_node_missing_paths(self) -> None:
        """read_pdfs with no paths should record error, not crash."""
        from dscribe.agent.nodes import node_read_pdfs

        state = initial_state("p1", [])
        result = node_read_pdfs(state)

        assert "read_pdfs_failed" in result.get("completed_steps", [])
        assert len(result.get("errors", [])) > 0

    def test_generate_summary_node(self) -> None:
        """generate_summary should assemble a DischargeSummary from state."""
        from dscribe.agent.nodes import node_generate_summary

        state = initial_state("test_patient", [])
        state["diagnoses"] = [
            Diagnosis(
                name="Pneumonia",
                diagnosis_type="principal",
                fact=_fact("Pneumonia"),
            )
        ]
        state["extracted_documents"] = [_make_doc()]
        state["clinician_flags"] = []

        result = node_generate_summary(state)

        assert "generate_summary" in result.get("completed_steps", [])
        summary = result.get("discharge_summary")
        assert summary is not None
        assert isinstance(summary, DischargeSummary)
        assert summary.principal_diagnosis is not None
        assert summary.principal_diagnosis.name == "Pneumonia"

    def test_generate_summary_is_always_draft(self) -> None:
        """Discharge summary must always be marked as draft."""
        from dscribe.agent.nodes import node_generate_summary

        state = initial_state("test_patient", [])
        result = node_generate_summary(state)

        summary = result.get("discharge_summary")
        if summary:
            assert summary.is_draft
            assert "DRAFT" in summary.DRAFT_NOTICE

    def test_write_outputs_without_summary_records_error(self) -> None:
        """write_outputs called without a summary should record error."""
        from dscribe.agent.nodes import node_write_outputs

        state = initial_state("test_patient", [])
        # No discharge_summary in state
        result = node_write_outputs(state)

        assert "write_outputs_failed" in result.get("completed_steps", [])
        assert len(result.get("errors", [])) > 0


class TestIterationLimit:
    def test_iteration_cap_enforced(self) -> None:
        """Agent must not run more than MAX_ITERATIONS steps."""
        from dscribe.agent.graph import _router
        from dscribe.config import settings

        state = initial_state("p1", ["/tmp/a.pdf"])
        state["iteration_count"] = settings.max_iterations  # At limit

        from langgraph.graph import END
        result = _router(state)
        assert result == END


class TestEscalationFlags:
    def test_missing_demographics_flagged(self) -> None:
        """Missing demographics must generate a critical flag."""
        from dscribe.tools.escalation import generate_escalation_flags

        state = initial_state("p1", [])
        state["extracted_documents"] = [_make_doc()]
        # demographics is None by default
        flags = generate_escalation_flags(state)

        missing_demo = [
            f for f in flags
            if "Demographics" in f.related_section or "demographics" in f.description.lower()
        ]
        assert len(missing_demo) >= 1
        assert all(f.severity in ("critical", "high") for f in missing_demo)

    def test_missing_principal_diagnosis_flagged(self) -> None:
        """Missing principal diagnosis must generate a critical flag."""
        from dscribe.tools.escalation import generate_escalation_flags

        state = initial_state("p1", [])
        state["diagnoses"] = []
        flags = generate_escalation_flags(state)

        diag_flags = [f for f in flags if "Diagnosis" in f.related_section]
        assert len(diag_flags) >= 1
        assert any(f.severity == "critical" for f in diag_flags)

    def test_no_duplicate_flags(self) -> None:
        """Escalation should not duplicate flags already in state."""
        from dscribe.tools.escalation import generate_escalation_flags

        existing_flag = ClinicianFlag(
            flag_type="missing_data",
            severity="critical",
            description="MISSING - Patient Demographics could not be extracted from source documents.",
            related_section="Patient Demographics",
            action_required="Clinician must provide Patient Demographics before finalising discharge summary.",
        )
        state = initial_state("p1", [])
        state["clinician_flags"] = [existing_flag]
        flags = generate_escalation_flags(state)

        # The description that was already in state should not appear again
        new_descriptions = [f.description for f in flags]
        assert existing_flag.description not in new_descriptions
