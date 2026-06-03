"""
LangGraph Graph Definition.

Wires together all nodes and the planner into a genuine agent loop.
The planner decides which node to call next; no tool ordering is hardcoded.
"""

from __future__ import annotations

import structlog
from langgraph.graph import END, START, StateGraph

from dscribe.agent.nodes import (
    node_detect_conflicts,
    node_detect_pending_results,
    node_extract_clinical_data,
    node_extract_demographics,
    node_extract_diagnoses,
    node_extract_medications,
    node_generate_flags,
    node_generate_summary,
    node_read_pdfs,
    node_reconcile_medications,
    node_check_drug_interactions,
    node_write_outputs,
)
from dscribe.agent.planner import run_planner
from dscribe.config import settings
from dscribe.state import AgentState

log = structlog.get_logger(__name__)

# ── Iteration safety guard ────────────────────────────────────────────────────
MAX_ITERATIONS = settings.max_iterations


def _router(state: AgentState) -> str:
    """Route from the planner to the next node based on state["next_action"]."""
    action = state.get("next_action", "done")
    iteration = state.get("iteration_count", 0)

    if iteration >= MAX_ITERATIONS:
        log.warning("max_iterations_reached", iteration=iteration)
        # Force write_outputs if we have a summary, else done
        if state.get("discharge_summary") and not state.get("output_paths"):
            return "write_outputs"
        return END  # type: ignore[return-value]

    route_map = {
        "read_pdfs": "read_pdfs",
        "extract_demographics": "extract_demographics",
        "extract_diagnoses": "extract_diagnoses",
        "extract_medications": "extract_medications",
        "extract_clinical_data": "extract_clinical_data",
        "reconcile_medications": "reconcile_medications",
        "check_drug_interactions": "check_drug_interactions",
        "detect_conflicts": "detect_conflicts",
        "detect_pending_results": "detect_pending_results",
        "generate_flags": "generate_flags",
        "generate_summary": "generate_summary",
        "write_outputs": "write_outputs",
        "done": END,
    }
    return route_map.get(action, END)  # type: ignore[return-value]


def build_graph() -> StateGraph:
    """Build and compile the LangGraph agent graph."""
    graph = StateGraph(AgentState)

    # ── Register nodes ────────────────────────────────────────────────
    graph.add_node("planner", run_planner)
    graph.add_node("read_pdfs", node_read_pdfs)
    graph.add_node("extract_demographics", node_extract_demographics)
    graph.add_node("extract_diagnoses", node_extract_diagnoses)
    graph.add_node("extract_medications", node_extract_medications)
    graph.add_node("extract_clinical_data", node_extract_clinical_data)
    graph.add_node("reconcile_medications", node_reconcile_medications)
    graph.add_node("check_drug_interactions", node_check_drug_interactions)
    graph.add_node("detect_conflicts", node_detect_conflicts)
    graph.add_node("detect_pending_results", node_detect_pending_results)
    graph.add_node("generate_flags", node_generate_flags)
    graph.add_node("generate_summary", node_generate_summary)
    graph.add_node("write_outputs", node_write_outputs)

    # ── Entry point ───────────────────────────────────────────────────
    graph.add_edge(START, "planner")

    # ── Planner routes to any tool ────────────────────────────────────
    graph.add_conditional_edges(
        "planner",
        _router,
        {
            "read_pdfs": "read_pdfs",
            "extract_demographics": "extract_demographics",
            "extract_diagnoses": "extract_diagnoses",
            "extract_medications": "extract_medications",
            "extract_clinical_data": "extract_clinical_data",
            "reconcile_medications": "reconcile_medications",
            "check_drug_interactions": "check_drug_interactions",
            "detect_conflicts": "detect_conflicts",
            "detect_pending_results": "detect_pending_results",
            "generate_flags": "generate_flags",
            "generate_summary": "generate_summary",
            "write_outputs": "write_outputs",
            END: END,
        },
    )

    # ── After every tool node, return to planner ──────────────────────
    tool_nodes = [
        "read_pdfs",
        "extract_demographics",
        "extract_diagnoses",
        "extract_medications",
        "extract_clinical_data",
        "reconcile_medications",
        "check_drug_interactions",
        "detect_conflicts",
        "detect_pending_results",
        "generate_flags",
        "generate_summary",
    ]
    for node_name in tool_nodes:
        graph.add_edge(node_name, "planner")

    # write_outputs is the terminal action
    graph.add_edge("write_outputs", END)

    return graph


def run_agent(patient_id: str, pdf_paths: list[str]) -> AgentState:
    """
    Run the discharge summary agent for a patient.

    Args:
        patient_id: Unique patient identifier string.
        pdf_paths: List of absolute paths to patient PDF files.

    Returns:
        Final AgentState with all extracted data and output paths.
    """
    from dscribe.state import initial_state

    log.info("agent_start", patient_id=patient_id, pdf_count=len(pdf_paths))

    graph = build_graph()
    app = graph.compile()

    init = initial_state(patient_id, pdf_paths)
    final_state = app.invoke(init)

    log.info(
        "agent_done",
        patient_id=patient_id,
        iterations=final_state.get("iteration_count", 0),
        flags=len(final_state.get("clinician_flags", [])),
        conflicts=len(final_state.get("conflicts", [])),
        outputs=final_state.get("output_paths", {}),
    )

    return final_state
