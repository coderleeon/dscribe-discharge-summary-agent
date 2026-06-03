"""
Pydantic models for Dscribe.

All extracted clinical data is represented as strongly-typed Pydantic models.
Every clinical fact carries evidence provenance (source document, page, snippet).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Foundation
# ─────────────────────────────────────────────────────────────────────────────


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return str(uuid4())


class Fact(BaseModel):
    """An evidence-backed clinical fact.

    Every piece of clinical information in the discharge summary must be backed
    by a Fact. Facts without evidence must never appear as confirmed findings.
    """

    value: str = Field(description="The extracted clinical value")
    source_document: str = Field(description="Name of the source document")
    page_number: int = Field(ge=0, description="1-indexed page number in source")
    evidence_snippet: str = Field(
        description="Verbatim text snippet from source supporting this fact"
    )
    confidence: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        description="Extraction confidence 0.0–1.0"
    )


# ─────────────────────────────────────────────────────────────────────────────
# PDF Extraction
# ─────────────────────────────────────────────────────────────────────────────


class ExtractedPage(BaseModel):
    """Raw text extracted from a single PDF page."""

    page_number: int = Field(ge=1)
    text: str
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    extraction_method: Literal["text", "ocr_vision_llm", "ocr_tesseract", "failed"]
    word_count: int = Field(default=0)

    def model_post_init(self, __context: object) -> None:
        self.word_count = len(self.text.split())


class ExtractedDocument(BaseModel):
    """A fully extracted patient document (PDF file)."""

    document_name: str
    document_path: str
    document_type: Literal[
        "admission_note",
        "progress_note",
        "discharge_note",
        "lab_results",
        "medication_record",
        "imaging_report",
        "unknown",
    ]
    pages: list[ExtractedPage]
    extraction_method: str
    extraction_confidence: float
    total_pages: int
    extracted_pages: int
    extraction_errors: list[str] = Field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Concatenated text from all pages with page markers."""
        parts: list[str] = []
        for page in self.pages:
            parts.append(f"\n[PAGE {page.page_number}]\n{page.text}")
        return "\n".join(parts)

    @property
    def has_content(self) -> bool:
        return any(p.text.strip() for p in self.pages)


# ─────────────────────────────────────────────────────────────────────────────
# Demographics
# ─────────────────────────────────────────────────────────────────────────────


class PatientDemographics(BaseModel):
    """Patient demographic information extracted from clinical documents."""

    patient_name: Optional[Fact] = None
    date_of_birth: Optional[Fact] = None
    patient_id: Optional[Fact] = None
    gender: Optional[Fact] = None
    address: Optional[Fact] = None
    phone: Optional[Fact] = None
    insurance: Optional[Fact] = None
    next_of_kin: Optional[Fact] = None
    attending_physician: Optional[Fact] = None

    def missing_fields(self) -> list[str]:
        """Return names of fields that are None."""
        return [
            name
            for name, val in self.model_dump().items()
            if val is None
        ]


# ─────────────────────────────────────────────────────────────────────────────
# Clinical Data
# ─────────────────────────────────────────────────────────────────────────────


class Diagnosis(BaseModel):
    """A clinical diagnosis explicitly documented in source notes."""

    name: str
    diagnosis_type: Literal["principal", "secondary"]
    fact: Fact
    icd_code: Optional[str] = None


class Procedure(BaseModel):
    """A clinical procedure documented in source notes."""

    name: str
    fact: Fact
    procedure_date: Optional[str] = None
    performing_provider: Optional[str] = None


class Medication(BaseModel):
    """A medication record (admission or discharge)."""

    name: str
    dose: Optional[str] = None
    frequency: Optional[str] = None
    route: Optional[str] = None
    indication: Optional[str] = None
    fact: Fact


# ─────────────────────────────────────────────────────────────────────────────
# Reconciliation
# ─────────────────────────────────────────────────────────────────────────────


class MedicationChange(BaseModel):
    """A change detected between admission and discharge medication lists."""

    medication_name: str
    change_type: Literal[
        "added", "removed", "dose_changed", "frequency_changed", "route_changed"
    ]
    admission_value: Optional[str] = None
    discharge_value: Optional[str] = None
    documented_reason: Optional[str] = None
    requires_reconciliation: bool = True
    flag_message: str = Field(
        default="MEDICATION RECONCILIATION REQUIRED – no documented reason"
    )
    evidence: Optional[Fact] = None


# ─────────────────────────────────────────────────────────────────────────────
# Conflicts
# ─────────────────────────────────────────────────────────────────────────────


class Conflict(BaseModel):
    """A factual conflict between two source notes.

    Conflicts are NEVER auto-resolved. Both sources are preserved for
    clinician review.
    """

    conflict_id: str = Field(default_factory=_new_id)
    conflict_type: Literal[
        "diagnosis", "medication", "date", "procedure", "demographic", "lab_value",
        "other",
    ]
    description: str
    source_1: Fact
    source_2: Fact
    resolution: str = Field(
        default="CLINICIAN REVIEW REQUIRED – conflict preserved, not auto-resolved"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pending Results
# ─────────────────────────────────────────────────────────────────────────────


class PendingResult(BaseModel):
    """A test, lab, culture, or imaging result still pending at discharge."""

    result_type: Literal["lab", "culture", "imaging", "pathology", "other"]
    description: str
    expected_date: Optional[str] = None
    clinical_significance: Optional[str] = None
    fact: Fact


# ─────────────────────────────────────────────────────────────────────────────
# Clinician Flags
# ─────────────────────────────────────────────────────────────────────────────


class ClinicianFlag(BaseModel):
    """A flag requiring clinician attention before discharge summary is finalized."""

    flag_id: str = Field(default_factory=_new_id)
    flag_type: Literal[
        "missing_data",
        "conflict",
        "pending_result",
        "medication_reconciliation",
        "extraction_failure",
        "ambiguity",
        "safety_concern",
    ]
    severity: Literal["critical", "high", "medium", "low"]
    description: str
    related_section: str
    action_required: str
    created_at: str = Field(default_factory=_utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# Agent Trace
# ─────────────────────────────────────────────────────────────────────────────


class TraceStep(BaseModel):
    """One step in the agent's reasoning and action trace."""

    step_number: int
    reasoning: str
    selected_tool: str
    tool_input: dict
    result: str
    state_update: str
    next_decision: str
    timestamp: str = Field(default_factory=_utcnow)
    error: Optional[str] = None
    duration_ms: Optional[float] = None


# ─────────────────────────────────────────────────────────────────────────────
# Discharge Summary
# ─────────────────────────────────────────────────────────────────────────────


class DischargeSummary(BaseModel):
    """Complete structured discharge summary (always a draft for clinician review)."""

    DRAFT_NOTICE: str = Field(
        default=(
            "⚠️  THIS IS A DRAFT FOR CLINICIAN REVIEW. "
            "NOT FOR CLINICAL USE. "
            "Every fact must be verified before finalization."
        )
    )

    patient_id: str
    generated_at: str = Field(default_factory=_utcnow)
    is_draft: bool = True

    # Demographics
    demographics: Optional[PatientDemographics] = None
    admission_date: Optional[Fact] = None
    discharge_date: Optional[Fact] = None

    # Clinical content
    principal_diagnosis: Optional[Diagnosis] = None
    secondary_diagnoses: list[Diagnosis] = Field(default_factory=list)
    hospital_course: Optional[Fact] = None
    procedures: list[Procedure] = Field(default_factory=list)

    # Medications
    admission_medications: list[Medication] = Field(default_factory=list)
    discharge_medications: list[Medication] = Field(default_factory=list)
    medication_changes: list[MedicationChange] = Field(default_factory=list)

    # Other clinical data
    allergies: list[Fact] = Field(default_factory=list)
    followup_instructions: list[Fact] = Field(default_factory=list)
    pending_results: list[PendingResult] = Field(default_factory=list)
    discharge_condition: Optional[Fact] = None

    # Safety outputs
    clinician_flags: list[ClinicianFlag] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)

    @property
    def has_critical_flags(self) -> bool:
        return any(f.severity == "critical" for f in self.clinician_flags)

    @property
    def missing_mandatory_sections(self) -> list[str]:
        """List sections that are missing and must be flagged."""
        missing = []
        if self.demographics is None:
            missing.append("demographics")
        if self.admission_date is None:
            missing.append("admission_date")
        if self.discharge_date is None:
            missing.append("discharge_date")
        if self.principal_diagnosis is None:
            missing.append("principal_diagnosis")
        if self.hospital_course is None:
            missing.append("hospital_course")
        if self.discharge_condition is None:
            missing.append("discharge_condition")
        return missing
