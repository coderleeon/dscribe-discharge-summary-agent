"""
LangGraph Node implementations.

Each node corresponds to one agent action. Nodes receive the full AgentState,
perform their work, and return a partial state dict with only the fields they
update.

Every node:
- Logs its start and completion
- Records errors in state["errors"] – never crashes the graph
- Appends to state["completed_steps"] on success
"""

from __future__ import annotations

import time

import structlog

from dscribe.models import DischargeSummary, TraceStep
from dscribe.state import AgentState

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Node: Read PDFs
# ─────────────────────────────────────────────────────────────────────────────


def node_read_pdfs(state: AgentState) -> dict:
    """Read and OCR all patient PDFs."""
    log.info("node_start", node="read_pdfs")
    t0 = time.monotonic()
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))

    try:
        from dscribe.tools.pdf_reader import read_all_pdfs

        pdf_paths = state.get("pdf_paths", [])
        if not pdf_paths:
            errors.append("No PDF paths provided to read_pdfs node.")
            return {
                "errors": errors,
                "completed_steps": completed + ["read_pdfs_failed"],
            }

        docs = read_all_pdfs(pdf_paths)
        elapsed = (time.monotonic() - t0) * 1000

        log.info(
            "node_done",
            node="read_pdfs",
            docs=len(docs),
            ms=f"{elapsed:.0f}",
        )
        return {
            "extracted_documents": docs,
            "errors": errors,
            "completed_steps": completed + ["read_pdfs"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"read_pdfs node failed: {exc}"
        log.error("node_error", node="read_pdfs", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["read_pdfs_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Extract Demographics
# ─────────────────────────────────────────────────────────────────────────────


def node_extract_demographics(state: AgentState) -> dict:
    """Extract patient demographics, admission date, and discharge date."""
    log.info("node_start", node="extract_demographics")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))

    try:
        from dscribe.tools.medication_extractor import extract_demographics_and_dates

        docs = state.get("extracted_documents", [])
        result = extract_demographics_and_dates(docs)

        return {
            "demographics": result.get("demographics"),
            "admission_date": result.get("admission_date"),
            "discharge_date": result.get("discharge_date"),
            "errors": errors,
            "completed_steps": completed + ["extract_demographics"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"extract_demographics node failed: {exc}"
        log.error("node_error", node="extract_demographics", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["extract_demographics_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Extract Diagnoses
# ─────────────────────────────────────────────────────────────────────────────


def node_extract_diagnoses(state: AgentState) -> dict:
    """Extract all explicitly documented diagnoses."""
    log.info("node_start", node="extract_diagnoses")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))

    try:
        from dscribe.tools.diagnosis_extractor import extract_diagnoses

        docs = state.get("extracted_documents", [])
        diagnoses = extract_diagnoses(docs)

        return {
            "diagnoses": diagnoses,
            "errors": errors,
            "completed_steps": completed + ["extract_diagnoses"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"extract_diagnoses node failed: {exc}"
        log.error("node_error", node="extract_diagnoses", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["extract_diagnoses_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Extract Medications
# ─────────────────────────────────────────────────────────────────────────────


def node_extract_medications(state: AgentState) -> dict:
    """Extract admission and discharge medication lists."""
    log.info("node_start", node="extract_medications")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))

    try:
        from dscribe.tools.medication_extractor import extract_medications

        docs = state.get("extracted_documents", [])
        admission, discharge = extract_medications(docs)

        return {
            "admission_medications": admission,
            "discharge_medications": discharge,
            "errors": errors,
            "completed_steps": completed + ["extract_medications"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"extract_medications node failed: {exc}"
        log.error("node_error", node="extract_medications", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["extract_medications_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Extract Clinical Data
# ─────────────────────────────────────────────────────────────────────────────


def node_extract_clinical_data(state: AgentState) -> dict:
    """Extract hospital course, procedures, allergies, follow-up, discharge condition."""
    log.info("node_start", node="extract_clinical_data")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))

    try:
        from dscribe.tools.medication_extractor import extract_clinical_data

        docs = state.get("extracted_documents", [])
        result = extract_clinical_data(docs)

        return {
            "hospital_course": result.get("hospital_course"),
            "procedures": result.get("procedures", []),
            "allergies": result.get("allergies", []),
            "followup_instructions": result.get("followup_instructions", []),
            "discharge_condition": result.get("discharge_condition"),
            "errors": errors,
            "completed_steps": completed + ["extract_clinical_data"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"extract_clinical_data node failed: {exc}"
        log.error("node_error", node="extract_clinical_data", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["extract_clinical_data_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Reconcile Medications
# ─────────────────────────────────────────────────────────────────────────────


def node_reconcile_medications(state: AgentState) -> dict:
    """Compare admission vs discharge medications and flag changes."""
    log.info("node_start", node="reconcile_medications")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))
    existing_flags = list(state.get("clinician_flags", []))

    try:
        from dscribe.tools.reconciliation import reconcile_medications

        admission = state.get("admission_medications", [])
        discharge = state.get("discharge_medications", [])

        changes, new_flags = reconcile_medications(admission, discharge)

        return {
            "medication_changes": changes,
            "clinician_flags": existing_flags + new_flags,
            "errors": errors,
            "completed_steps": completed + ["reconcile_medications"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"reconcile_medications node failed: {exc}"
        log.error("node_error", node="reconcile_medications", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["reconcile_medications_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Check Drug Interactions
# ─────────────────────────────────────────────────────────────────────────────


def node_check_drug_interactions(state: AgentState) -> dict:
    """Check extracted discharge medications against a drug interaction database."""
    log.info("node_start", node="check_drug_interactions")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))
    existing_flags = list(state.get("clinician_flags", []))

    try:
        from dscribe.tools.drug_interactions import check_drug_interactions

        discharge = state.get("discharge_medications", [])
        new_flags = check_drug_interactions(discharge)

        return {
            "clinician_flags": existing_flags + new_flags,
            "errors": errors,
            "completed_steps": completed + ["check_drug_interactions"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"check_drug_interactions node failed: {exc}"
        log.error("node_error", node="check_drug_interactions", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["check_drug_interactions_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Detect Conflicts
# ─────────────────────────────────────────────────────────────────────────────


def node_detect_conflicts(state: AgentState) -> dict:
    """Detect factual conflicts across all source documents."""
    log.info("node_start", node="detect_conflicts")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))
    existing_flags = list(state.get("clinician_flags", []))

    try:
        from dscribe.tools.conflict_detector import detect_conflicts

        docs = state.get("extracted_documents", [])
        diagnoses = state.get("diagnoses", [])
        admission_meds = state.get("admission_medications", [])
        discharge_meds = state.get("discharge_medications", [])

        new_conflicts, new_flags = detect_conflicts(
            docs, diagnoses, admission_meds, discharge_meds
        )

        return {
            "conflicts": new_conflicts,
            "clinician_flags": existing_flags + new_flags,
            "errors": errors,
            "completed_steps": completed + ["detect_conflicts"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"detect_conflicts node failed: {exc}"
        log.error("node_error", node="detect_conflicts", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["detect_conflicts_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Detect Pending Results
# ─────────────────────────────────────────────────────────────────────────────


def node_detect_pending_results(state: AgentState) -> dict:
    """Identify all pending lab/culture/imaging results."""
    log.info("node_start", node="detect_pending_results")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))
    existing_flags = list(state.get("clinician_flags", []))

    try:
        from dscribe.tools.pending_results import detect_pending_results

        docs = state.get("extracted_documents", [])
        new_results, new_flags = detect_pending_results(docs)

        return {
            "pending_results": new_results,
            "clinician_flags": existing_flags + new_flags,
            "errors": errors,
            "completed_steps": completed + ["detect_pending_results"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"detect_pending_results node failed: {exc}"
        log.error("node_error", node="detect_pending_results", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["detect_pending_results_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Generate Flags
# ─────────────────────────────────────────────────────────────────────────────


def node_generate_flags(state: AgentState) -> dict:
    """Run safety escalation to generate all remaining clinician flags."""
    log.info("node_start", node="generate_flags")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))
    existing_flags = list(state.get("clinician_flags", []))

    try:
        from dscribe.tools.escalation import generate_escalation_flags

        new_flags = generate_escalation_flags(state)

        return {
            "clinician_flags": existing_flags + new_flags,
            "errors": errors,
            "completed_steps": completed + ["generate_flags"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"generate_flags node failed: {exc}"
        log.error("node_error", node="generate_flags", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["generate_flags_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Generate Summary
# ─────────────────────────────────────────────────────────────────────────────


def node_generate_summary(state: AgentState) -> dict:
    """Assemble the structured DischargeSummary from all extracted data."""
    log.info("node_start", node="generate_summary")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))

    try:
        # Pick principal diagnosis (first one with type=principal, else first overall)
        diagnoses = state.get("diagnoses", [])
        principal = next(
            (d for d in diagnoses if d.diagnosis_type == "principal"), None
        )
        if principal is None and diagnoses:
            principal = diagnoses[0]

        secondary = [d for d in diagnoses if d != principal]

        summary = DischargeSummary(
            patient_id=state.get("patient_id", "unknown"),
            demographics=state.get("demographics"),
            admission_date=state.get("admission_date"),
            discharge_date=state.get("discharge_date"),
            principal_diagnosis=principal,
            secondary_diagnoses=secondary,
            hospital_course=state.get("hospital_course"),
            procedures=state.get("procedures", []),
            admission_medications=state.get("admission_medications", []),
            discharge_medications=state.get("discharge_medications", []),
            medication_changes=state.get("medication_changes", []),
            allergies=state.get("allergies", []),
            followup_instructions=state.get("followup_instructions", []),
            pending_results=state.get("pending_results", []),
            discharge_condition=state.get("discharge_condition"),
            clinician_flags=state.get("clinician_flags", []),
            conflicts=state.get("conflicts", []),
        )

        log.info(
            "node_done",
            node="generate_summary",
            flags=len(summary.clinician_flags),
            conflicts=len(summary.conflicts),
            diagnoses=len(diagnoses),
        )

        return {
            "discharge_summary": summary,
            "errors": errors,
            "completed_steps": completed + ["generate_summary"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"generate_summary node failed: {exc}"
        log.error("node_error", node="generate_summary", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["generate_summary_failed"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node: Write Outputs
# ─────────────────────────────────────────────────────────────────────────────


def node_write_outputs(state: AgentState) -> dict:
    """Write all output files to disk."""
    log.info("node_start", node="write_outputs")
    errors = list(state.get("errors", []))
    completed = list(state.get("completed_steps", []))

    try:
        from dscribe.output.writer import write_all_outputs

        summary = state.get("discharge_summary")
        if summary is None:
            errors.append("write_outputs called but no discharge_summary in state.")
            return {
                "errors": errors,
                "completed_steps": completed + ["write_outputs_failed"],
            }

        output_paths = write_all_outputs(
            patient_id=state.get("patient_id", "unknown"),
            summary=summary,
            trace=state.get("trace", []),
        )

        return {
            "output_paths": output_paths,
            "errors": errors,
            "completed_steps": completed + ["write_outputs"],
        }
    except Exception as exc:  # noqa: BLE001
        err = f"write_outputs node failed: {exc}"
        log.error("node_error", node="write_outputs", error=str(exc))
        errors.append(err)
        return {
            "errors": errors,
            "completed_steps": completed + ["write_outputs_failed"],
        }
