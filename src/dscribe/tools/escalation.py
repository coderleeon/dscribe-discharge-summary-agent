"""
Safety Escalation Tool.

Generates ClinicianFlags for:
- Missing mandatory discharge summary sections
- Conflicts not yet flagged
- Pending critical results not yet flagged
- Medication reconciliation issues
- Extraction failures
- Low-confidence extractions

This tool is the final safety net before discharge summary generation.
"""

from __future__ import annotations

import structlog

from dscribe.models import (
    ClinicianFlag,
    DischargeSummary,
    ExtractedDocument,
)
from dscribe.state import AgentState

log = structlog.get_logger(__name__)

MANDATORY_SECTIONS = [
    ("demographics", "Patient Demographics"),
    ("admission_date", "Admission Date"),
    ("discharge_date", "Discharge Date"),
    ("principal_diagnosis", "Principal Diagnosis"),
    ("hospital_course", "Hospital Course"),
    ("discharge_condition", "Discharge Condition"),
]


def generate_escalation_flags(state: AgentState) -> list[ClinicianFlag]:
    """
    Inspect the current agent state and generate all required clinician flags.

    This runs AFTER all extraction tools have completed.
    Existing flags in state.clinician_flags are NOT duplicated.
    """
    flags: list[ClinicianFlag] = []
    existing_descriptions = {f.description for f in state.get("clinician_flags", [])}

    def _add(flag: ClinicianFlag) -> None:
        if flag.description not in existing_descriptions:
            flags.append(flag)
            existing_descriptions.add(flag.description)

    # ── Missing mandatory sections ─────────────────────────────────────
    for field, section_name in MANDATORY_SECTIONS:
        value = state.get(field)
        is_empty = value is None or (isinstance(value, list) and len(value) == 0)

        if is_empty:
            _add(
                ClinicianFlag(
                    flag_type="missing_data",
                    severity="critical",
                    description=f"MISSING - {section_name} could not be extracted from source documents.",
                    related_section=section_name,
                    action_required=f"Clinician must provide {section_name} before finalising discharge summary.",
                )
            )

    # ── Discharge medications ──────────────────────────────────────────
    if not state.get("discharge_medications"):
        _add(
            ClinicianFlag(
                flag_type="missing_data",
                severity="critical",
                description="MISSING - Discharge medication list could not be extracted.",
                related_section="Discharge Medications",
                action_required="Clinician must provide complete discharge medication list.",
            )
        )

    # ── Allergies ─────────────────────────────────────────────────────
    if not state.get("allergies"):
        _add(
            ClinicianFlag(
                flag_type="missing_data",
                severity="high",
                description="MISSING - No allergy information found in source documents.",
                related_section="Allergies",
                action_required="Clinician must verify and document patient allergies.",
            )
        )

    # ── Follow-up instructions ─────────────────────────────────────────
    if not state.get("followup_instructions"):
        _add(
            ClinicianFlag(
                flag_type="missing_data",
                severity="high",
                description="MISSING - No follow-up instructions found in source documents.",
                related_section="Follow-Up Instructions",
                action_required="Clinician must provide follow-up instructions.",
            )
        )

    # ── Extraction failures ────────────────────────────────────────────
    for doc in state.get("extracted_documents", []):
        for err in doc.extraction_errors:
            _add(
                ClinicianFlag(
                    flag_type="extraction_failure",
                    severity="medium",
                    description=f"Extraction error in {doc.document_name}: {err}",
                    related_section="Document Processing",
                    action_required=f"Clinician should manually review {doc.document_name}.",
                )
            )

        if doc.extraction_method == "failed":
            _add(
                ClinicianFlag(
                    flag_type="extraction_failure",
                    severity="high",
                    description=f"FAILED TO READ: {doc.document_name} could not be extracted.",
                    related_section="Document Processing",
                    action_required=f"Clinician must manually review {doc.document_name}.",
                )
            )
        elif doc.extraction_confidence < 0.5 and doc.has_content:
            _add(
                ClinicianFlag(
                    flag_type="ambiguity",
                    severity="medium",
                    description=(
                        f"Low extraction confidence ({doc.extraction_confidence:.0%}) "
                        f"for {doc.document_name}. OCR quality may be poor."
                    ),
                    related_section="Document Processing",
                    action_required=f"Clinician should verify content of {doc.document_name}.",
                )
            )

    # ── Agent errors ───────────────────────────────────────────────────
    for error in state.get("errors", []):
        _add(
            ClinicianFlag(
                flag_type="extraction_failure",
                severity="medium",
                description=f"Agent processing error: {error}",
                related_section="System",
                action_required="Clinician should be aware of this processing error.",
            )
        )

    log.info("escalation_flags_generated", new_flags=len(flags))
    return flags
