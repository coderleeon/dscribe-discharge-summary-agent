"""LangGraph AgentState definition for Dscribe."""

from __future__ import annotations

from typing import Optional

from typing_extensions import TypedDict

from dscribe.models import (
    ClinicianFlag,
    Conflict,
    DischargeSummary,
    Diagnosis,
    ExtractedDocument,
    Fact,
    Medication,
    MedicationChange,
    PatientDemographics,
    PendingResult,
    Procedure,
    TraceStep,
)


class AgentState(TypedDict, total=False):
    """
    Shared state threaded through the LangGraph agent.

    All fields use plain Python types (list/dict) rather than Annotated
    reducers so nodes can replace the entire list with an updated version.
    This gives nodes full control over state transitions.
    """

    # ── Inputs ────────────────────────────────────────────────────────
    patient_id: str
    pdf_paths: list[str]

    # ── Extraction ────────────────────────────────────────────────────
    extracted_documents: list[ExtractedDocument]
    demographics: Optional[PatientDemographics]

    # ── Clinical data ─────────────────────────────────────────────────
    diagnoses: list[Diagnosis]
    procedures: list[Procedure]
    admission_medications: list[Medication]
    discharge_medications: list[Medication]
    medication_changes: list[MedicationChange]
    pending_results: list[PendingResult]
    allergies: list[Fact]
    followup_instructions: list[Fact]
    discharge_condition: Optional[Fact]
    admission_date: Optional[Fact]
    discharge_date: Optional[Fact]
    hospital_course: Optional[Fact]

    # ── Safety ────────────────────────────────────────────────────────
    conflicts: list[Conflict]
    clinician_flags: list[ClinicianFlag]

    # ── Output ────────────────────────────────────────────────────────
    discharge_summary: Optional[DischargeSummary]
    output_paths: dict[str, str]

    # ── Agent control ─────────────────────────────────────────────────
    trace: list[TraceStep]
    iteration_count: int
    next_action: str
    errors: list[str]
    completed_steps: list[str]


def initial_state(patient_id: str, pdf_paths: list[str]) -> AgentState:
    """Return a clean initial agent state for a patient."""
    return AgentState(
        patient_id=patient_id,
        pdf_paths=pdf_paths,
        extracted_documents=[],
        demographics=None,
        diagnoses=[],
        procedures=[],
        admission_medications=[],
        discharge_medications=[],
        medication_changes=[],
        pending_results=[],
        allergies=[],
        followup_instructions=[],
        discharge_condition=None,
        admission_date=None,
        discharge_date=None,
        hospital_course=None,
        conflicts=[],
        clinician_flags=[],
        discharge_summary=None,
        output_paths={},
        trace=[],
        iteration_count=0,
        next_action="read_pdfs",
        errors=[],
        completed_steps=[],
    )
