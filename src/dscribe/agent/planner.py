"""
LangGraph Planner Node.

The planner is an LLM-driven decision maker that inspects the current agent
state and dynamically decides the next tool to invoke.

This is the core of the genuine agent loop – no tool ordering is hardcoded.
"""

from __future__ import annotations

import structlog

from dscribe.llm_client import llm_complete_json
from dscribe.state import AgentState

log = structlog.get_logger(__name__)

AVAILABLE_ACTIONS = {
    "read_pdfs": (
        "Read and OCR all patient PDFs to extract raw text. "
        "Must be the first action."
    ),
    "extract_demographics": (
        "Extract patient name, DOB, ID, gender, admission date, "
        "and discharge date from documents."
    ),
    "extract_diagnoses": (
        "Extract all explicitly documented diagnoses from clinical notes. "
        "Never infer."
    ),
    "extract_medications": (
        "Extract admission and discharge medication lists from documents."
    ),
    "extract_clinical_data": (
        "Extract hospital course summary, procedures, allergies, "
        "follow-up instructions, and discharge condition."
    ),
    "reconcile_medications": (
        "Compare admission vs discharge medications to detect changes. "
        "Requires both medication lists to be extracted first."
    ),
    "detect_conflicts": (
        "Detect factual conflicts between different clinical notes. "
        "Best run after main extraction is complete."
    ),
    "check_drug_interactions": (
        "Check extracted discharge medications against a drug interaction database. "
        "Requires discharge medications to be extracted first."
    ),
    "detect_pending_results": (
        "Identify lab, culture, and imaging results still pending at discharge."
    ),
    "generate_flags": (
        "Generate clinician flags for all missing data, conflicts, and issues. "
        "Run after all extraction is complete."
    ),
    "generate_summary": (
        "Assemble the final structured discharge summary from extracted data. "
        "Run only after all other steps are complete."
    ),
    "write_outputs": (
        "Write all output files (MD summary, JSON, trace, reports). "
        "Final step – only run after summary is generated."
    ),
    "done": (
        "Terminate the agent. Use ONLY if outputs have been written OR "
        "if the maximum iteration limit prevents further progress."
    ),
}


def _build_state_summary(state: AgentState) -> str:
    """Build a human-readable summary of current extraction status."""
    completed = state.get("completed_steps", [])
    errors = state.get("errors", [])

    lines = [
        f"Iteration: {state.get('iteration_count', 0)}/20",
        f"Completed steps: {completed or ['none']}",
        "",
        "Current data status:",
        f"  PDFs read: {'YES' if state.get('extracted_documents') else 'NO'}",
        f"  Demographics: {'YES' if state.get('demographics') else 'NO'}",
        f"  Admission date: {'YES' if state.get('admission_date') else 'NO'}",
        f"  Discharge date: {'YES' if state.get('discharge_date') else 'NO'}",
        f"  Diagnoses: {len(state.get('diagnoses', []))} found",
        f"  Procedures: {len(state.get('procedures', []))} found",
        f"  Admission medications: {len(state.get('admission_medications', []))} found",
        f"  Discharge medications: {len(state.get('discharge_medications', []))} found",
        f"  Medication changes: {len(state.get('medication_changes', []))} found",
        f"  Allergies: {len(state.get('allergies', []))} found",
        f"  Follow-up instructions: {len(state.get('followup_instructions', []))} found",
        f"  Hospital course: {'YES' if state.get('hospital_course') else 'NO'}",
        f"  Discharge condition: {'YES' if state.get('discharge_condition') else 'NO'}",
        f"  Pending results: {len(state.get('pending_results', []))} found",
        f"  Conflicts: {len(state.get('conflicts', []))} found",
        f"  Clinician flags: {len(state.get('clinician_flags', []))} found",
        f"  Discharge summary: {'GENERATED' if state.get('discharge_summary') else 'NOT YET'}",
        f"  Outputs written: {'YES' if state.get('output_paths') else 'NO'}",
    ]

    if errors:
        lines.append(f"\nErrors encountered: {errors}")

    return "\n".join(lines)


PLANNER_SYSTEM = """\
You are the planning agent for a clinical discharge summary system.

Your role: Inspect the current extraction state and decide the SINGLE BEST next action.

CRITICAL PRINCIPLES:
1. Clinical safety first – never choose an action that would fabricate data.
2. Never mark 'done' until outputs have been written.
3. Never run 'generate_summary' before all extraction is complete.
4. Never run 'write_outputs' before the summary is generated.
5. Never run 'reconcile_medications' unless BOTH admission AND discharge medications are extracted.
6. 'read_pdfs' must ALWAYS be the very first action.
7. Every step should make forward progress.

DECISION LOGIC:
- If PDFs not read → read_pdfs
- If PDFs read but demographics missing → extract_demographics
- If demographics done but diagnoses not done → extract_diagnoses
- If diagnoses done but medications not done → extract_medications
- If medications done but clinical data (hospital course, allergies, etc.) missing → extract_clinical_data
- If all main extraction done but reconciliation not done → reconcile_medications
- If reconciliation done but drug interactions not checked → check_drug_interactions
- If drug interactions done but conflicts not checked → detect_conflicts
- If conflicts done but pending results not checked → detect_pending_results
- If all extraction done but flags not generated → generate_flags
- If flags done but summary not generated → generate_summary
- If summary generated but outputs not written → write_outputs
- If outputs written → done

Return ONLY valid JSON:
{
  "action": "<action_name>",
  "reasoning": "<clear explanation of why this action is needed now>",
  "next_decision": "<what you plan to do after this action completes>"
}
"""


def run_planner(state: AgentState) -> dict:
    """
    Run the LLM planner to decide the next action.

    Returns a partial state dict with updated next_action and trace entry.
    """
    iteration = state.get("iteration_count", 0) + 1
    state_summary = _build_state_summary(state)

    actions_desc = "\n".join(
        f"  - {name}: {desc}" for name, desc in AVAILABLE_ACTIONS.items()
    )

    user_prompt = (
        f"CURRENT STATE:\n{state_summary}\n\n"
        f"AVAILABLE ACTIONS:\n{actions_desc}\n\n"
        "What is the single best next action? Return JSON only."
    )

    log.info("planner_start", iteration=iteration)

    try:
        result = llm_complete_json(PLANNER_SYSTEM, user_prompt)
        action = result.get("action", "done").strip()
        reasoning = result.get("reasoning", "No reasoning provided")
        next_decision = result.get("next_decision", "")

        # Safety: validate action is known
        if action not in AVAILABLE_ACTIONS:
            log.warning("planner_unknown_action", action=action)
            action = _fallback_action(state)
            reasoning = f"[Fallback] Planner returned unknown action, using: {action}"
            next_decision = ""

    except Exception as exc:  # noqa: BLE001
        log.error("planner_failed", error=str(exc))
        action = _fallback_action(state)
        reasoning = f"[Fallback] Planner LLM failed ({exc}), using: {action}"
        next_decision = ""

    log.info("planner_decision", action=action, iteration=iteration)

    from dscribe.models import TraceStep

    trace_step = TraceStep(
        step_number=iteration,
        reasoning=reasoning,
        selected_tool=action,
        tool_input={"state_summary": state_summary},
        result=f"Planned action: {action}",
        state_update=f"next_action → {action}",
        next_decision=next_decision,
    )

    existing_trace = state.get("trace", [])

    return {
        "next_action": action,
        "iteration_count": iteration,
        "trace": existing_trace + [trace_step],
    }


def _fallback_action(state: AgentState) -> str:
    """Deterministic fallback when the planner LLM fails."""
    completed = set(state.get("completed_steps", []))

    if not state.get("extracted_documents"):
        return "read_pdfs"
    if not state.get("demographics"):
        return "extract_demographics"
    if not state.get("diagnoses"):
        return "extract_diagnoses"
    if not state.get("admission_medications") and not state.get("discharge_medications"):
        return "extract_medications"
    if not state.get("hospital_course"):
        return "extract_clinical_data"
    if not state.get("medication_changes") and "reconcile_medications" not in completed:
        return "reconcile_medications"
    if "check_drug_interactions" not in completed:
        return "check_drug_interactions"
    if "detect_conflicts" not in completed:
        return "detect_conflicts"
    if "detect_pending_results" not in completed:
        return "detect_pending_results"
    if "generate_flags" not in completed:
        return "generate_flags"
    if not state.get("discharge_summary"):
        return "generate_summary"
    if not state.get("output_paths"):
        return "write_outputs"
    return "done"
