"""
Discharge Summary Generator.

Renders the structured DischargeSummary into:
- Human-readable Markdown
- Structured JSON

Every section clearly indicates:
- Confirmed (with evidence citation)
- Missing (MISSING – CLINICIAN REVIEW REQUIRED)
- Pending (PENDING – result not yet available)
- Requires Clinician Review (conflicts, reconciliation flags)
"""

from __future__ import annotations

from typing import Optional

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
)

_MISSING = "⚠️  MISSING – CLINICIAN REVIEW REQUIRED"
_PENDING = "⏳ PENDING – result not yet available"
_REVIEW = "🔴 REQUIRES CLINICIAN REVIEW"


def _fact_md(fact: Optional[Fact], label: str, indent: str = "") -> str:
    """Render a single Fact as markdown with evidence citation."""
    if fact is None:
        return f"{indent}**{label}:** {_MISSING}"
    lines = [
        f"{indent}**{label}:** {fact.value}",
        f"{indent}*Evidence:* {fact.source_document}, p.{fact.page_number} – "
        f'"{fact.evidence_snippet}"',
        f"{indent}*Confidence:* {fact.confidence:.0%}",
    ]
    return "\n".join(lines)


def _section(title: str) -> str:
    return f"\n## {title}\n"


def generate_markdown(summary: DischargeSummary) -> str:
    """Generate a human-readable Markdown discharge summary."""
    lines: list[str] = []

    # ── Header ─────────────────────────────────────────────────────────
    lines.append("# DISCHARGE SUMMARY DRAFT")
    lines.append("")
    lines.append(f"> **{summary.DRAFT_NOTICE}**")
    lines.append("")
    lines.append(f"*Generated: {summary.generated_at}*  ")
    lines.append(f"*Patient ID: {summary.patient_id}*")

    if summary.has_critical_flags:
        lines.append("")
        lines.append(
            "🚨 **CRITICAL FLAGS PRESENT – This summary cannot be finalised "
            "without clinician review of all flags below.**"
        )

    # ── Demographics ────────────────────────────────────────────────────
    lines.append(_section("Patient Demographics"))
    demo = summary.demographics
    if demo is None:
        lines.append(_MISSING)
    else:
        for field, label in [
            ("patient_name", "Name"),
            ("patient_id", "Patient ID"),
            ("date_of_birth", "Date of Birth"),
            ("gender", "Gender"),
            ("address", "Address"),
            ("phone", "Phone"),
            ("insurance", "Insurance"),
            ("next_of_kin", "Next of Kin"),
            ("attending_physician", "Attending Physician"),
        ]:
            fact = getattr(demo, field, None)
            lines.append(_fact_md(fact, label))
            lines.append("")

    # ── Admission / Discharge Dates ─────────────────────────────────────
    lines.append(_section("Admission & Discharge Dates"))
    lines.append(_fact_md(summary.admission_date, "Admission Date"))
    lines.append("")
    lines.append(_fact_md(summary.discharge_date, "Discharge Date"))
    lines.append("")

    # ── Principal Diagnosis ─────────────────────────────────────────────
    lines.append(_section("Principal Diagnosis"))
    if summary.principal_diagnosis is None:
        lines.append(_MISSING)
    else:
        d = summary.principal_diagnosis
        lines.append(f"**{d.name}**")
        if d.icd_code:
            lines.append(f"*ICD Code:* {d.icd_code}")
        lines.append(
            f"*Evidence:* {d.fact.source_document}, p.{d.fact.page_number} – "
            f'"{d.fact.evidence_snippet}"'
        )
        lines.append(f"*Confidence:* {d.fact.confidence:.0%}")
    lines.append("")

    # ── Secondary Diagnoses ─────────────────────────────────────────────
    lines.append(_section("Secondary Diagnoses"))
    if not summary.secondary_diagnoses:
        lines.append("*None documented.*")
    else:
        for d in summary.secondary_diagnoses:
            lines.append(f"- **{d.name}**")
            if d.icd_code:
                lines.append(f"  *ICD:* {d.icd_code}")
            lines.append(
                f"  *Evidence:* {d.fact.source_document}, p.{d.fact.page_number} – "
                f'"{d.fact.evidence_snippet[:80]}"'
            )
    lines.append("")

    # ── Hospital Course ─────────────────────────────────────────────────
    lines.append(_section("Hospital Course"))
    if summary.hospital_course is None:
        lines.append(_MISSING)
    else:
        hc = summary.hospital_course
        lines.append(hc.value)
        lines.append("")
        lines.append(
            f"*Evidence:* {hc.source_document}, p.{hc.page_number}"
        )
    lines.append("")

    # ── Procedures ──────────────────────────────────────────────────────
    lines.append(_section("Procedures"))
    if not summary.procedures:
        lines.append("*No procedures documented.*")
    else:
        for proc in summary.procedures:
            entry = f"- **{proc.name}**"
            if proc.procedure_date:
                entry += f" ({proc.procedure_date})"
            if proc.performing_provider:
                entry += f" – {proc.performing_provider}"
            lines.append(entry)
            lines.append(
                f"  *Evidence:* {proc.fact.source_document}, p.{proc.fact.page_number} – "
                f'"{proc.fact.evidence_snippet[:80]}"'
            )
    lines.append("")

    # ── Discharge Medications ───────────────────────────────────────────
    lines.append(_section("Discharge Medications"))
    if not summary.discharge_medications:
        lines.append(_MISSING)
    else:
        for med in summary.discharge_medications:
            parts = [f"- **{med.name}**"]
            if med.dose:
                parts.append(med.dose)
            if med.frequency:
                parts.append(med.frequency)
            if med.route:
                parts.append(f"({med.route})")
            lines.append(" ".join(parts))
            lines.append(
                f"  *Evidence:* {med.fact.source_document}, p.{med.fact.page_number}"
            )
    lines.append("")

    # ── Medication Changes From Admission ───────────────────────────────
    lines.append(_section("Medication Changes From Admission"))
    if not summary.medication_changes:
        lines.append("*No medication changes detected or reconciliation completed.*")
    else:
        for change in summary.medication_changes:
            lines.append(f"- **{change.medication_name}** – {change.change_type.replace('_', ' ').upper()}")
            if change.admission_value:
                lines.append(f"  *Admission:* {change.admission_value}")
            if change.discharge_value:
                lines.append(f"  *Discharge:* {change.discharge_value}")
            if change.documented_reason:
                lines.append(f"  *Reason:* {change.documented_reason}")
            if change.requires_reconciliation:
                lines.append(f"  🔴 {change.flag_message}")
    lines.append("")

    # ── Allergies ───────────────────────────────────────────────────────
    lines.append(_section("Allergies"))
    if not summary.allergies:
        lines.append(_MISSING)
    else:
        for allergy in summary.allergies:
            lines.append(
                f"- {allergy.value}  "
                f"*(Evidence: {allergy.source_document}, p.{allergy.page_number})*"
            )
    lines.append("")

    # ── Follow-Up Instructions ──────────────────────────────────────────
    lines.append(_section("Follow-Up Instructions"))
    if not summary.followup_instructions:
        lines.append(_MISSING)
    else:
        for fi in summary.followup_instructions:
            lines.append(f"- {fi.value}")
            lines.append(
                f"  *(Evidence: {fi.source_document}, p.{fi.page_number})*"
            )
    lines.append("")

    # ── Pending Results ─────────────────────────────────────────────────
    lines.append(_section("Pending Results"))
    if not summary.pending_results:
        lines.append("*No pending results identified.*")
    else:
        for pr in summary.pending_results:
            lines.append(f"- **{pr.description}** `[{pr.result_type.upper()}]` {_PENDING}")
            if pr.expected_date:
                lines.append(f"  *Expected:* {pr.expected_date}")
            if pr.clinical_significance:
                lines.append(f"  *Significance:* {pr.clinical_significance}")
            lines.append(
                f"  *Evidence:* {pr.fact.source_document}, p.{pr.fact.page_number} – "
                f'"{pr.fact.evidence_snippet[:80]}"'
            )
    lines.append("")

    # ── Discharge Condition ─────────────────────────────────────────────
    lines.append(_section("Discharge Condition"))
    lines.append(_fact_md(summary.discharge_condition, "Condition at Discharge"))
    lines.append("")

    # ── Conflicts ───────────────────────────────────────────────────────
    if summary.conflicts:
        lines.append(_section("Conflicts Detected"))
        lines.append(
            "> ⚠️  The following conflicts were detected between source documents. "
            "**Neither version has been chosen.** Clinician must resolve."
        )
        lines.append("")
        for i, c in enumerate(summary.conflicts, 1):
            lines.append(f"### Conflict {i}: {c.conflict_type.title()}")
            lines.append(f"**{c.description}**")
            lines.append(
                f"- Source 1: {c.source_1.source_document}, p.{c.source_1.page_number} – "
                f'"{c.source_1.evidence_snippet}"'
            )
            lines.append(
                f"- Source 2: {c.source_2.source_document}, p.{c.source_2.page_number} – "
                f'"{c.source_2.evidence_snippet}"'
            )
            lines.append(f"**{c.resolution}**")
            lines.append("")

    # ── Clinician Flags ─────────────────────────────────────────────────
    lines.append(_section("Clinician Flags"))
    if not summary.clinician_flags:
        lines.append("*No flags generated.*")
    else:
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        sorted_flags = sorted(
            summary.clinician_flags,
            key=lambda f: severity_order.get(f.severity, 99),
        )
        for flag in sorted_flags:
            icon = {"critical": "🚨", "high": "🔴", "medium": "🟡", "low": "🟢"}.get(
                flag.severity, "❓"
            )
            lines.append(
                f"{icon} **[{flag.severity.upper()}]** `{flag.flag_type}` – "
                f"{flag.description}"
            )
            lines.append(f"  *Action:* {flag.action_required}")
            lines.append("")

    # ── Footer ──────────────────────────────────────────────────────────
    lines.append("---")
    lines.append("")
    lines.append(
        "*This discharge summary was generated by an AI agent and is a **DRAFT** "
        "for clinician review only. It must not be used as a finalized clinical "
        "document without verification by a qualified clinician.*"
    )

    return "\n".join(lines)
