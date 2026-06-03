# Dscribe Discharge Summary Agent - Master Specification

## Objective

Build an agentic AI system that converts raw patient source-note PDFs into a clinically safe discharge summary draft for clinician review.

The system must prioritize safety over completeness.

Never invent clinical facts.

Every fact must be traceable to evidence in source documents.

The generated discharge summary is always a draft for clinician review and must never be treated as a finalized clinical document.

---

# Core Requirements

## Required Output Sections

* Patient Demographics
* Admission Date
* Discharge Date
* Principal Diagnosis
* Secondary Diagnoses
* Hospital Course
* Procedures
* Discharge Medications
* Medication Changes From Admission
* Allergies
* Follow-Up Instructions
* Pending Results
* Discharge Condition

---

# Non-Negotiable Safety Rules

## Rule 1

Never fabricate information.

If evidence is unavailable:

"MISSING - CLINICIAN REVIEW REQUIRED"

---

## Rule 2

Never infer diagnoses.

Only extract diagnoses explicitly documented in source notes.

---

## Rule 3

Never infer medication changes.

If a medication is added, removed, or modified without a documented reason:

"MEDICATION RECONCILIATION REQUIRED"

---

## Rule 4

If conflicting information exists:

* Flag the conflict
* Preserve both sources
* Escalate for clinician review

Never choose a winner automatically.

---

## Rule 5

Pending results must remain pending.

Never generate estimated or likely values.

---

## Rule 6

Every fact in the discharge summary must have supporting evidence.

Facts without evidence must never appear as confirmed facts.

---

# Evidence-Based Extraction

The system must operate on evidence-backed facts.

All extracted entities must be represented as Fact objects.

The discharge summary generator may only use validated Fact objects.

If evidence is missing:

* Mark field as MISSING
* Generate clinician flag
* Exclude from confirmed findings

---

# Fact Model

Every extracted fact must follow:

Fact:

* value
* source_document
* page_number
* evidence_snippet
* confidence

Example:

{
"value": "Diabetic Ketoacidosis",
"source_document": "Discharge Note",
"page_number": 4,
"evidence_snippet": "Diagnosis: Diabetic Ketoacidosis",
"confidence": 1.0
}

---

# Architecture

Use LangGraph.

Implement a genuine agent loop.

Do NOT implement:

PDF -> LLM -> Summary

The agent must:

1. Assess current state
2. Determine missing information
3. Decide what information is required next
4. Select an appropriate tool
5. Execute tool
6. Validate results
7. Update state
8. Re-plan
9. Continue until completion or iteration limit

The agent must dynamically decide which tool to call next.

Tool ordering must not be hardcoded.

---

# Agent State

AgentState

Fields:

* patient_id
* extracted_documents
* diagnoses
* procedures
* admission_medications
* discharge_medications
* medication_changes
* pending_results
* allergies
* followup_instructions
* discharge_condition
* conflicts
* clinician_flags
* discharge_summary
* trace
* iteration_count

---

# Required Tools

## PDF Reader Tool

Input:

* PDF path

Output:

* Extracted text
* Page references
* Source document metadata

Requirements:

* Support text PDFs
* Support scanned PDFs
* OCR fallback when extraction fails
* Preserve page numbers
* Preserve document names
* Handle corrupted files gracefully
* Return extraction confidence when available

---

## Diagnosis Extraction Tool

Return:

* diagnosis
* evidence
* source page
* confidence

Only return explicitly documented diagnoses.

---

## Medication Extraction Tool

Return:

* medication
* dose
* frequency
* source page
* evidence

---

## Medication Reconciliation Tool

Compare:

Admission Medications

vs

Discharge Medications

Detect:

* Added medications
* Removed medications
* Dose changes
* Frequency changes

If reason unavailable:

Generate clinician flag.

Never infer reasons.

---

## Conflict Detection Tool

Identify:

* Diagnosis conflicts
* Medication conflicts
* Date conflicts
* Procedure conflicts

Never auto-resolve conflicts.

Always preserve evidence for both sides.

---

## Pending Results Tool

Detect:

* Pending laboratory tests
* Pending cultures
* Awaited imaging reports
* Missing reports

Return evidence.

---

## Safety Escalation Tool

Generate clinician flags for:

* Missing mandatory fields
* Conflicting information
* Pending critical results
* Medication reconciliation issues
* Failed extractions
* Unresolved ambiguities

---

# Failure Handling

Every tool call must support:

* Retry
* Timeout
* Graceful failure handling

Failure must never appear as success.

If a tool fails:

* Log failure
* Retry
* Fallback if possible
* Escalate if unresolved

The system must never crash because a single tool failed.

---

# Observability

Every agent action must be logged.

For each step store:

* Step Number
* Reasoning
* Selected Tool
* Input
* Result
* State Update
* Next Decision

Example:

Step 5

Reasoning:
Need discharge medications.

Tool:
MedicationExtractor

Result:
4 medications identified.

Next Decision:
Run medication reconciliation.

---

# Iteration Control

Maximum iterations:

20

The agent must terminate safely when:

* All required sections are complete
* Maximum iterations reached
* No further progress is possible

---

# Output Requirements

Generate:

1. Human-readable discharge summary
2. Structured JSON discharge summary
3. Clinician flags
4. Conflict report
5. Pending results report
6. Agent trace

Every section must clearly indicate:

* Confirmed
* Missing
* Pending
* Requires Clinician Review

---

# Output Format

Every confirmed fact must include evidence.

Example:

Diagnosis:
Diabetic Ketoacidosis

Evidence:
Discharge Note
Page 4

"Diagnosis: Diabetic Ketoacidosis"

---

# Coding Standards

Use:

* Python 3.11+
* LangGraph
* Pydantic
* PyMuPDF
* Structured Logging

Preferred:

* uv
* pytest

Requirements:

* Strong typing everywhere
* Pydantic models for all structured data
* Modular architecture
* Clear separation of tools
* No unstructured dictionaries where models are appropriate

---

# Testing Requirements

Provide tests for:

* PDF ingestion
* OCR fallback
* Medication reconciliation
* Conflict detection
* Pending result detection
* Agent loop execution
* Failure recovery

---

# Final Deliverables

The implementation must generate:

outputs/
patient_x_summary.md
patient_x_summary.json

traces/
patient_x_trace.json

reports/
patient_x_conflicts.json
patient_x_clinician_flags.json

Repository must contain:

* Runnable source code
* Tests
* README
* Generated outputs
* Generated traces

No placeholder implementations.

No TODOs.

No fake success paths.

---

# Stretch Goal

Implement simulated clinician review.

Generate:

(draft, corrected_draft) pairs

Reward:

1 - normalized_edit_distance

Possible approaches:

* Contextual Bandit
* Correction Memory
* Preference Optimization
* Reward Model Selection

Requirements:

* Show measurable improvement
* Report before/after metrics
* Preserve all safety guarantees
* Never optimize at the expense of factual correctness

---

# Success Criteria

The highest priority is clinical safety.

The system should:

* Never fabricate
* Never silently resolve conflicts
* Never hide uncertainty
* Always provide evidence
* Always escalate unresolved issues

When uncertain, prefer escalation over guessing.
