"""
Output Writer.

Writes all agent outputs to the configured output directories:
  outputs/<patient_id>/<patient_id>_summary.md
  outputs/<patient_id>/<patient_id>_summary.json
  traces/<patient_id>/<patient_id>_trace.json
  reports/<patient_id>/<patient_id>_conflicts.json
  reports/<patient_id>/<patient_id>_clinician_flags.json
"""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from dscribe.config import settings
from dscribe.models import DischargeSummary, TraceStep
from dscribe.output.summary_generator import generate_markdown

log = structlog.get_logger(__name__)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_all_outputs(
    patient_id: str,
    summary: DischargeSummary,
    trace: list[TraceStep],
) -> dict[str, str]:
    """
    Write all output artefacts for a patient.

    Returns a dict mapping output type → absolute file path.
    """
    pid = patient_id.replace(" ", "_").replace("/", "_")

    outputs_dir = Path(settings.outputs_dir) / pid
    traces_dir = Path(settings.traces_dir) / pid
    reports_dir = Path(settings.reports_dir) / pid

    for d in [outputs_dir, traces_dir, reports_dir]:
        _ensure_dir(d)

    paths: dict[str, str] = {}

    # ── 1. Human-readable Markdown summary ─────────────────────────────
    md_path = outputs_dir / f"{pid}_summary.md"
    md_content = generate_markdown(summary)
    md_path.write_text(md_content, encoding="utf-8")
    paths["summary_md"] = str(md_path.resolve())
    log.info("written", file=str(md_path))

    # ── 2. Structured JSON summary ──────────────────────────────────────
    json_path = outputs_dir / f"{pid}_summary.json"
    json_path.write_text(
        summary.model_dump_json(indent=2), encoding="utf-8"
    )
    paths["summary_json"] = str(json_path.resolve())
    log.info("written", file=str(json_path))

    # ── 3. Agent trace ──────────────────────────────────────────────────
    trace_path = traces_dir / f"{pid}_trace.json"
    trace_data = {
        "patient_id": patient_id,
        "total_steps": len(trace),
        "steps": [step.model_dump() for step in trace],
    }
    trace_path.write_text(
        json.dumps(trace_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths["trace"] = str(trace_path.resolve())
    log.info("written", file=str(trace_path))

    # ── 4. Conflict report ──────────────────────────────────────────────
    conflicts_path = reports_dir / f"{pid}_conflicts.json"
    conflicts_data = {
        "patient_id": patient_id,
        "total_conflicts": len(summary.conflicts),
        "conflicts": [c.model_dump() for c in summary.conflicts],
    }
    conflicts_path.write_text(
        json.dumps(conflicts_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths["conflicts"] = str(conflicts_path.resolve())
    log.info("written", file=str(conflicts_path))

    # ── 5. Clinician flags report ───────────────────────────────────────
    flags_path = reports_dir / f"{pid}_clinician_flags.json"
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    sorted_flags = sorted(
        summary.clinician_flags,
        key=lambda f: severity_order.get(f.severity, 99),
    )
    flags_data = {
        "patient_id": patient_id,
        "total_flags": len(sorted_flags),
        "critical": sum(1 for f in sorted_flags if f.severity == "critical"),
        "high": sum(1 for f in sorted_flags if f.severity == "high"),
        "medium": sum(1 for f in sorted_flags if f.severity == "medium"),
        "low": sum(1 for f in sorted_flags if f.severity == "low"),
        "flags": [f.model_dump() for f in sorted_flags],
    }
    flags_path.write_text(
        json.dumps(flags_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths["clinician_flags"] = str(flags_path.resolve())
    log.info("written", file=str(flags_path))

    log.info(
        "all_outputs_written",
        patient_id=patient_id,
        files=list(paths.values()),
    )
    return paths
