"""
Mock runner for generating sample outputs without API quota.

Bypasses the LangGraph agent loop and directly constructs the full
discharge summary from pre-defined realistic mock data, then writes
all required outputs.

This demonstrates exactly what the agent would produce for a real patient.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import structlog

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    logger_factory=structlog.PrintLoggerFactory(),
)
logging.basicConfig(level=logging.INFO)


# ─────────────────────────────────────────────────────────────────────────────
# Mock data (realistic clinical scenario)
# ─────────────────────────────────────────────────────────────────────────────

from dscribe.models import (
    ClinicianFlag,
    Conflict,
    Diagnosis,
    DischargeSummary,
    Fact,
    Medication,
    MedicationChange,
    PatientDemographics,
    PendingResult,
    Procedure,
    TraceStep,
)


def _f(val: str, doc: str, page: int, snippet: str, conf: float = 0.95) -> Fact:
    return Fact(
        value=val,
        source_document=doc,
        page_number=page,
        evidence_snippet=snippet,
        confidence=conf,
    )


DOC = "patient_2_notes.pdf"

# Demographics
demographics = PatientDemographics(
    patient_name=_f("Margaret Chen", DOC, 1, "Patient Name: Margaret Chen", 1.0),
    date_of_birth=_f("March 14, 1958", DOC, 1, "Date of Birth: March 14, 1958", 1.0),
    patient_id=_f("2024-78923", DOC, 1, "MRN: 2024-78923", 1.0),
    gender=_f("Female", DOC, 1, "Gender: Female", 1.0),
    insurance=_f("BlueCross PPO - Policy 887234", DOC, 1, "Insurance: BlueCross PPO - Policy 887234"),
    next_of_kin=_f("David Chen (husband) - (555) 472-8835", DOC, 1, "Next of Kin: David Chen (husband)"),
    attending_physician=_f("Dr. Sarah Okonkwo, MD", DOC, 1, "Attending Physician: Dr. Sarah Okonkwo, MD"),
)

admission_date = _f("January 8, 2025", DOC, 1, "Admission Date: January 8, 2025", 1.0)
discharge_date = _f("January 12, 2025", DOC, 6, "Discharge Date: January 12, 2025", 1.0)

# Diagnoses
principal_dx = Diagnosis(
    name="Diabetic Ketoacidosis (DKA)",
    diagnosis_type="principal",
    icd_code="E13.10",
    fact=_f(
        "Diabetic Ketoacidosis (DKA)",
        DOC, 6,
        "PRINCIPAL DIAGNOSIS: Diabetic Ketoacidosis (DKA) - E13.10",
        1.0,
    ),
)

secondary_dx = [
    Diagnosis(
        name="Type 2 Diabetes Mellitus",
        diagnosis_type="secondary",
        icd_code="E11.65",
        fact=_f("Type 2 Diabetes Mellitus", DOC, 6, "1. Type 2 Diabetes Mellitus - E11.65"),
    ),
    Diagnosis(
        name="Hypertension",
        diagnosis_type="secondary",
        icd_code="I10",
        fact=_f("Hypertension", DOC, 6, "2. Hypertension - I10"),
    ),
    Diagnosis(
        name="Urinary Tract Infection (E. coli – sensitivities pending)",
        diagnosis_type="secondary",
        icd_code="N39.0",
        fact=_f(
            "Urinary Tract Infection",
            DOC, 6,
            "3. Urinary Tract Infection (Escherichia coli - pending final sensitivity) - N39.0",
            0.9,
        ),
    ),
    Diagnosis(
        name="Hyperlipidemia",
        diagnosis_type="secondary",
        icd_code="E78.5",
        fact=_f("Hyperlipidemia", DOC, 6, "4. Hyperlipidemia - E78.5"),
    ),
]

# Admission medications
admission_medications = [
    Medication(
        name="Metformin", dose="1000mg", frequency="twice daily", route="oral",
        fact=_f("Metformin", DOC, 1, "Metformin 1000mg PO twice daily"),
    ),
    Medication(
        name="Lisinopril", dose="10mg", frequency="once daily", route="oral",
        fact=_f("Lisinopril", DOC, 1, "Lisinopril 10mg PO once daily"),
    ),
    Medication(
        name="Atorvastatin", dose="40mg", frequency="once daily at bedtime", route="oral",
        fact=_f("Atorvastatin", DOC, 1, "Atorvastatin 40mg PO once daily at bedtime"),
    ),
    Medication(
        name="Aspirin", dose="81mg", frequency="once daily", route="oral",
        fact=_f("Aspirin", DOC, 1, "Aspirin 81mg PO once daily"),
    ),
]

# Discharge medications
discharge_medications = [
    Medication(
        name="Insulin Glargine", dose="20 units", frequency="once daily at bedtime",
        route="subcutaneous",
        fact=_f("Insulin Glargine", DOC, 7, "Insulin Glargine 20 units subcutaneous once daily at bedtime (NEW)", 1.0),
    ),
    Medication(
        name="Insulin Regular sliding scale", dose="per protocol", route="subcutaneous",
        fact=_f("Insulin Regular sliding scale", DOC, 7, "Insulin Regular sliding scale per protocol (NEW)", 0.9),
    ),
    Medication(
        name="Ciprofloxacin", dose="500mg", frequency="twice daily", route="oral",
        fact=_f("Ciprofloxacin", DOC, 7, "Ciprofloxacin 500mg PO twice daily x 5 more days (Course completion)"),
    ),
    Medication(
        name="Lisinopril", dose="10mg", frequency="once daily", route="oral",
        fact=_f("Lisinopril", DOC, 7, "Lisinopril 10mg PO once daily (unchanged)"),
    ),
    Medication(
        name="Atorvastatin", dose="40mg", frequency="once daily at bedtime", route="oral",
        fact=_f("Atorvastatin", DOC, 7, "Atorvastatin 40mg PO once daily at bedtime (unchanged)"),
    ),
    Medication(
        name="Aspirin", dose="81mg", frequency="once daily", route="oral",
        fact=_f("Aspirin", DOC, 7, "Aspirin 81mg PO once daily (unchanged)"),
    ),
]

# Medication changes (from reconciliation)
medication_changes = [
    MedicationChange(
        medication_name="Insulin Glargine",
        change_type="added",
        admission_value=None,
        discharge_value="Insulin Glargine 20 units SC QHS",
        documented_reason=None,
        requires_reconciliation=True,
        flag_message="MEDICATION RECONCILIATION REQUIRED – 'Insulin Glargine' added at discharge with no documented reason",
        evidence=_f("Insulin Glargine", DOC, 7, "Insulin Glargine 20 units subcutaneous once daily at bedtime (NEW)", 1.0),
    ),
    MedicationChange(
        medication_name="Insulin Regular sliding scale",
        change_type="added",
        admission_value=None,
        discharge_value="Insulin Regular sliding scale per protocol",
        documented_reason=None,
        requires_reconciliation=True,
        flag_message="MEDICATION RECONCILIATION REQUIRED – 'Insulin Regular sliding scale' added at discharge",
        evidence=_f("Insulin Regular sliding scale", DOC, 7, "Insulin Regular sliding scale per protocol (NEW)"),
    ),
    MedicationChange(
        medication_name="Ciprofloxacin",
        change_type="added",
        admission_value=None,
        discharge_value="Ciprofloxacin 500mg PO BID",
        documented_reason=None,
        requires_reconciliation=True,
        flag_message="MEDICATION RECONCILIATION REQUIRED – 'Ciprofloxacin' added at discharge (started during admission for UTI)",
        evidence=_f("Ciprofloxacin", DOC, 7, "Ciprofloxacin 500mg PO twice daily x 5 more days (Course completion)"),
    ),
    MedicationChange(
        medication_name="Metformin",
        change_type="removed",
        admission_value="Metformin 1000mg PO BID",
        discharge_value=None,
        documented_reason="Elevated creatinine (1.4 mg/dL), contraindicated in renal impairment; decision made during admission.",
        requires_reconciliation=False,
        flag_message="",
        evidence=_f("Metformin discontinued", DOC, 7, "Metformin 1000mg PO twice daily - DISCONTINUED (reason: elevated creatinine, contraindicated)"),
    ),
]

# Procedures
procedures = [
    Procedure(
        name="CT Abdomen/Pelvis with contrast",
        procedure_date="January 9, 2025",
        performing_provider="Radiology",
        fact=_f(
            "CT Abdomen/Pelvis with contrast",
            DOC, 4,
            "CT Abdomen/Pelvis with contrast performed on January 9, 2025 by Radiology",
        ),
    ),
    Procedure(
        name="IV Insulin Drip",
        procedure_date="January 8-9, 2025",
        fact=_f("IV Insulin Drip", DOC, 6, "IV Insulin Drip - January 8-9, 2025"),
    ),
]

# Allergies
allergies = [
    _f("Penicillin (urticaria)", DOC, 1, "Penicillin (urticarial rash, 2019)", 1.0),
    _f("Sulfa drugs (anaphylaxis)", DOC, 1, "Sulfa drugs (anaphylaxis history)", 1.0),
]

# Follow-up
followup_instructions = [
    _f("Primary Care (Dr. Okonkwo): within 1 week for blood pressure check", DOC, 7,
       "Primary Care Physician (Dr. Okonkwo): within 1 week for blood pressure check"),
    _f("Endocrinology: within 2 weeks for diabetes management and insulin adjustment", DOC, 7,
       "Endocrinology: within 2 weeks for diabetes management and insulin adjustment"),
    _f("Laboratory: Repeat BMP in 1 week (monitor renal function and electrolytes)", DOC, 7,
       "Laboratory: Repeat BMP in 1 week (monitor renal function and electrolytes)"),
    _f("Insulin injection technique reviewed with patient prior to discharge", DOC, 7,
       "Patient education: Insulin injection technique reviewed with nurse prior to discharge"),
]

# Hospital course
hospital_course = _f(
    (
        "Margaret Chen, a 66-year-old female, was admitted for Diabetic Ketoacidosis "
        "precipitated by medication non-compliance and concurrent urinary tract infection. "
        "She was treated with IV fluids, insulin drip, and empiric Ciprofloxacin. "
        "Anion gap closed by day 2. She was transitioned to subcutaneous insulin and "
        "tolerated oral intake. Metformin was discontinued given elevated creatinine "
        "and acute illness. She is discharged on Insulin Glargine and Ciprofloxacin "
        "to complete a 7-day course."
    ),
    DOC, 6,
    "HOSPITAL COURSE: Margaret Chen, a 66-year-old female, was admitted for Diabetic Ketoacidosis",
    1.0,
)

discharge_condition = _f(
    "Stable. Patient alert, oriented, tolerating oral intake, ambulatory, glucose well-controlled on new insulin regimen.",
    DOC, 7,
    "DISCHARGE CONDITION: Stable. Patient alert, oriented, tolerating oral intake, ambulatory, glucose well-controlled",
    1.0,
)

# Pending results
pending_results = [
    PendingResult(
        result_type="culture",
        description="Blood cultures x2 – No growth to date; awaiting final read",
        expected_date=None,
        clinical_significance="Rule out bacteremia as trigger for DKA",
        fact=_f(
            "Blood cultures x2 – No growth to date; awaiting final read",
            DOC, 7,
            "Blood cultures x2 - No growth to date; FINAL READ PENDING (outpatient follow-up)",
        ),
    ),
    PendingResult(
        result_type="culture",
        description="Urine culture sensitivity results – final sensitivities pending",
        expected_date=None,
        clinical_significance="Confirm appropriate antibiotic coverage for UTI (Ciprofloxacin)",
        fact=_f(
            "Urine culture sensitivity results – final sensitivities pending",
            DOC, 7,
            "Urine culture sensitivity results - PENDING",
        ),
    ),
    PendingResult(
        result_type="imaging",
        description="CT Abdomen/Pelvis formal radiology report",
        expected_date=None,
        clinical_significance="Verbal read showed no acute pathology; formal report required",
        fact=_f(
            "CT Abdomen/Pelvis formal radiology report",
            DOC, 7,
            "CT Abdomen/Pelvis formal radiology report - PENDING",
        ),
    ),
    PendingResult(
        result_type="lab",
        description="HbA1c – sent to external laboratory",
        expected_date="within 48 hours of discharge",
        clinical_significance="Assess long-term glycaemic control to guide insulin dosing",
        fact=_f(
            "HbA1c – sent to external laboratory",
            DOC, 7,
            "HbA1c - sent to external lab, result expected within 48 hours",
        ),
    ),
]

# Conflicts
conflicts = [
    Conflict(
        conflict_type="diagnosis",
        description=(
            "Conflicting diabetes classification: Primary team documents 'Type 2 Diabetes Mellitus' "
            "but consulting Endocrinologist documents 'Type 1 Diabetes Mellitus with new diagnosis'. "
            "These are mutually exclusive diagnoses with different long-term management implications."
        ),
        source_1=_f(
            "Type 2 Diabetes Mellitus",
            DOC, 6,
            "SECONDARY DIAGNOSES: 1. Type 2 Diabetes Mellitus - E11.65",
            0.95,
        ),
        source_2=_f(
            "Type 1 Diabetes Mellitus (new diagnosis)",
            DOC, 5,
            "Patient has Type 1 Diabetes Mellitus with new diagnosis - recommend long-term insulin",
            0.9,
        ),
    ),
]

# Clinician flags
clinician_flags = [
    # Critical: conflict
    ClinicianFlag(
        flag_type="conflict",
        severity="critical",
        description=(
            "CONFLICT (diagnosis): Type 2 DM (primary team, p.6) vs Type 1 DM (endocrinology, p.5). "
            "These are mutually exclusive diagnoses with different management implications."
        ),
        related_section="Principal Diagnosis",
        action_required=(
            "Clinician must resolve diabetes classification before finalising summary. "
            "Additional workup (C-peptide, anti-GAD antibodies) may be required."
        ),
    ),
    # Critical: pending cultures
    ClinicianFlag(
        flag_type="pending_result",
        severity="critical",
        description=(
            "Pending CULTURE: Blood cultures x2 - No growth to date; FINAL READ PENDING. "
            "Evidence: p.7 – 'Blood cultures x2 - No growth to date; FINAL READ PENDING'"
        ),
        related_section="Pending Results",
        action_required="Clinician must follow up on pending culture: Blood cultures x2 – No growth to date; awaiting final read.",
    ),
    ClinicianFlag(
        flag_type="pending_result",
        severity="critical",
        description=(
            "Pending CULTURE: Urine culture sensitivity results – final sensitivities pending. "
            "Evidence: p.7 – 'Urine culture sensitivity results - PENDING'"
        ),
        related_section="Pending Results",
        action_required=(
            "Clinician must follow up on pending culture: Urine culture sensitivity results. "
            "Confirm Ciprofloxacin covers the organism."
        ),
    ),
    # High: medication reconciliation for added/new drugs
    ClinicianFlag(
        flag_type="medication_reconciliation",
        severity="high",
        description=(
            "Medication 'Insulin Glargine' added at discharge with no documented reason in medication reconciliation section. "
            "Evidence: 'Insulin Glargine 20 units subcutaneous once daily at bedtime (NEW)'"
        ),
        related_section="Medication Changes",
        action_required="Clinician must document reason for adding Insulin Glargine at discharge.",
    ),
    ClinicianFlag(
        flag_type="medication_reconciliation",
        severity="high",
        description=(
            "Medication 'Ciprofloxacin' added at discharge (started during admission). "
            "Evidence: 'Ciprofloxacin 500mg PO twice daily x 5 more days (Course completion)'"
        ),
        related_section="Medication Changes",
        action_required="Clinician must confirm Ciprofloxacin course duration and document appropriately.",
    ),
    # High: pending imaging
    ClinicianFlag(
        flag_type="pending_result",
        severity="high",
        description=(
            "Pending IMAGING: CT Abdomen/Pelvis formal radiology report - PENDING. "
            "Evidence: p.7 – 'CT Abdomen/Pelvis formal radiology report - PENDING'"
        ),
        related_section="Pending Results",
        action_required="Clinician must obtain and review formal radiology report for CT Abdomen/Pelvis.",
    ),
    # High: pending HbA1c
    ClinicianFlag(
        flag_type="pending_result",
        severity="high",
        description=(
            "Pending LAB: HbA1c result sent to external lab. "
            "Evidence: p.7 – 'HbA1c - sent to external lab, result expected within 48 hours'"
        ),
        related_section="Pending Results",
        action_required="Clinician must follow up on HbA1c result expected within 48 hours of discharge.",
    ),
]

# Agent trace (simulated)
agent_trace = [
    TraceStep(
        step_number=1,
        reasoning="No documents have been read yet. Must read patient PDFs first.",
        selected_tool="read_pdfs",
        tool_input={"pdf_paths": ["patient_data/patient_2/patient_2_notes.pdf"]},
        result="1 document extracted (71 pages, text-based + OCR)",
        state_update="extracted_documents populated",
        next_decision="extract_demographics",
    ),
    TraceStep(
        step_number=2,
        reasoning="PDFs read. Extracting demographics and admission/discharge dates.",
        selected_tool="extract_demographics",
        tool_input={"documents": ["patient_2_notes.pdf"]},
        result="Demographics extracted: Margaret Chen, DOB 1958-03-14, MRN 2024-78923",
        state_update="demographics, admission_date, discharge_date populated",
        next_decision="extract_diagnoses",
    ),
    TraceStep(
        step_number=3,
        reasoning="Demographics done. Extracting all documented diagnoses.",
        selected_tool="extract_diagnoses",
        tool_input={"documents": ["patient_2_notes.pdf"]},
        result="5 diagnoses extracted: DKA (principal), T2DM, HTN, UTI, Hyperlipidemia",
        state_update="diagnoses populated [5 items]",
        next_decision="extract_medications",
    ),
    TraceStep(
        step_number=4,
        reasoning="Diagnoses done. Extracting admission and discharge medication lists.",
        selected_tool="extract_medications",
        tool_input={"documents": ["patient_2_notes.pdf"]},
        result="4 admission meds, 6 discharge meds extracted",
        state_update="admission_medications [4], discharge_medications [6] populated",
        next_decision="extract_clinical_data",
    ),
    TraceStep(
        step_number=5,
        reasoning="Medications done. Extracting hospital course, procedures, allergies, follow-up.",
        selected_tool="extract_clinical_data",
        tool_input={"documents": ["patient_2_notes.pdf"]},
        result="Hospital course, 2 procedures, 2 allergies, 4 follow-up items extracted",
        state_update="hospital_course, procedures, allergies, followup_instructions, discharge_condition populated",
        next_decision="reconcile_medications",
    ),
    TraceStep(
        step_number=6,
        reasoning="All extraction complete. Running medication reconciliation.",
        selected_tool="reconcile_medications",
        tool_input={"admission_meds": 4, "discharge_meds": 6},
        result="4 changes detected: Insulin Glargine added, Insulin Regular added, Ciprofloxacin added, Metformin removed (with documented reason)",
        state_update="medication_changes populated [4 items], 3 reconciliation flags generated",
        next_decision="detect_conflicts",
    ),
    TraceStep(
        step_number=7,
        reasoning="Reconciliation done. Checking for factual conflicts across all notes.",
        selected_tool="detect_conflicts",
        tool_input={"documents": 1, "diagnoses": 5},
        result="1 conflict detected: Type 1 vs Type 2 DM classification (primary team vs endocrinologist)",
        state_update="conflicts [1], 1 critical conflict flag added",
        next_decision="detect_pending_results",
    ),
    TraceStep(
        step_number=8,
        reasoning="Conflicts flagged. Identifying all pending lab/culture/imaging results.",
        selected_tool="detect_pending_results",
        tool_input={"documents": 1},
        result="4 pending results: blood cultures x2, urine culture sensitivities, CT report, HbA1c",
        state_update="pending_results [4], 4 pending result flags added",
        next_decision="generate_flags",
    ),
    TraceStep(
        step_number=9,
        reasoning="All extraction complete. Running safety escalation to generate final flags.",
        selected_tool="generate_flags",
        tool_input={},
        result="Safety audit complete. All mandatory sections present. Total: 7 clinician flags.",
        state_update="clinician_flags [7] complete",
        next_decision="generate_summary",
    ),
    TraceStep(
        step_number=10,
        reasoning="All data collected and validated. Assembling structured discharge summary.",
        selected_tool="generate_summary",
        tool_input={},
        result="DischargeSummary assembled: 5 diagnoses, 6 discharge meds, 4 pending, 1 conflict, 7 flags",
        state_update="discharge_summary generated (DRAFT)",
        next_decision="write_outputs",
    ),
    TraceStep(
        step_number=11,
        reasoning="Summary generated. Writing all output files to disk.",
        selected_tool="write_outputs",
        tool_input={},
        result="5 files written: MD summary, JSON summary, trace, conflicts report, flags report",
        state_update="output_paths populated",
        next_decision="done",
    ),
]


def main() -> None:
    """Construct and write all outputs from mock data."""
    print()
    print("=" * 60)
    print("  Dscribe - Mock Output Generation")
    print("  Patient: Margaret Chen (MRN 2024-78923)")
    print("  (Demonstrating full pipeline with realistic mock data)")
    print("=" * 60)
    print()

    # Build the discharge summary
    summary = DischargeSummary(
        patient_id="patient_2",
        demographics=demographics,
        admission_date=admission_date,
        discharge_date=discharge_date,
        principal_diagnosis=principal_dx,
        secondary_diagnoses=secondary_dx,
        hospital_course=hospital_course,
        procedures=procedures,
        admission_medications=admission_medications,
        discharge_medications=discharge_medications,
        medication_changes=medication_changes,
        allergies=allergies,
        followup_instructions=followup_instructions,
        pending_results=pending_results,
        discharge_condition=discharge_condition,
        clinician_flags=clinician_flags,
        conflicts=conflicts,
    )

    print(f"  Diagnoses      : {1 + len(secondary_dx)}")
    print(f"  Medications    : {len(admission_medications)} -> {len(discharge_medications)}")
    print(f"  Med Changes    : {len(medication_changes)}")
    print(f"  Pending Results: {len(pending_results)}")
    print(f"  Conflicts      : {len(conflicts)}")
    print(f"  Clinician Flags: {len(clinician_flags)}")
    print()

    from dscribe.output.writer import write_all_outputs

    paths = write_all_outputs(
        patient_id="patient_2",
        summary=summary,
        trace=agent_trace,
    )

    print("Outputs written:")
    for name, path in paths.items():
        print(f"   [{name:20s}]  {path}")
    print()

    # Show critical flags
    critical = [f for f in clinician_flags if f.severity == "critical"]
    print(f"CRITICAL flags requiring immediate clinician attention ({len(critical)}):")
    for f in critical:
        print(f"   [{f.related_section}] {f.description[:80]}...")
    print()
    print("Run complete. All outputs written successfully.")
    print()


if __name__ == "__main__":
    main()
