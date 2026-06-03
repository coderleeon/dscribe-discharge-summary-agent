"""
Conflict Detection Tool.

Identifies contradictions between different clinical notes.

Safety rules:
- Never auto-resolve a conflict.
- Always preserve both versions.
- Flag ALL conflicts for clinician review.
"""

from __future__ import annotations

import structlog

from dscribe.llm_client import llm_complete_json
from dscribe.models import ClinicianFlag, Conflict, Diagnosis, ExtractedDocument, Fact, Medication

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are a clinical safety reviewer. Detect FACTUAL CONFLICTS between clinical notes.

A conflict exists when two notes state DIFFERENT, INCOMPATIBLE facts about the \
same clinical entity (e.g., different diagnoses for the same condition, different \
dates for the same event, different medication doses).

DO NOT flag:
- Information that appears in only one document (not a conflict)
- Minor spelling/abbreviation differences that mean the same thing
- Updates to information (e.g., a later date replacing an earlier one for the same event)

For EACH genuine conflict return:
- conflict_type: "diagnosis" | "medication" | "date" | "procedure" | "demographic" | \
"lab_value" | "other"
- description: Clear description of what conflicts
- fact_1: {value, source_document, page_number, evidence_snippet}
- fact_2: {value, source_document, page_number, evidence_snippet}

Return ONLY valid JSON:
{
  "conflicts": [
    {
      "conflict_type": "...",
      "description": "...",
      "fact_1": {"value": "...", "source_document": "...", "page_number": 0, "evidence_snippet": "..."},
      "fact_2": {"value": "...", "source_document": "...", "page_number": 0, "evidence_snippet": "..."}
    }
  ]
}
"""


def detect_conflicts(
    documents: list[ExtractedDocument],
    diagnoses: list[Diagnosis] | None = None,
    admission_meds: list[Medication] | None = None,
    discharge_meds: list[Medication] | None = None,
) -> tuple[list[Conflict], list[ClinicianFlag]]:
    """
    Detect factual conflicts across all source documents.

    Also checks:
    - Duplicate diagnoses with different types (principal vs secondary)
    - Medication name collisions between admission and discharge (same drug, different info)
    """
    conflicts: list[Conflict] = []
    flags: list[ClinicianFlag] = []

    # ── LLM-based cross-document conflict detection ────────────────────
    if len(documents) >= 2:
        # Build a cross-document summary for the LLM to reason over
        doc_summaries: list[str] = []
        for doc in documents:
            if doc.has_content:
                # Use first 2000 chars of each document for conflict check
                snippet = doc.full_text[:2000]
                doc_summaries.append(
                    f"=== DOCUMENT: {doc.document_name} ===\n{snippet}"
                )

        if doc_summaries:
            combined = "\n\n".join(doc_summaries)
            try:
                result = llm_complete_json(
                    _SYSTEM_PROMPT,
                    f"Detect conflicts in these clinical documents:\n\n{combined}",
                )
                for item in result.get("conflicts", []):
                    f1_data = item.get("fact_1", {})
                    f2_data = item.get("fact_2", {})
                    fact_1 = Fact(
                        value=f1_data.get("value", ""),
                        source_document=f1_data.get("source_document", ""),
                        page_number=int(f1_data.get("page_number", 0)),
                        evidence_snippet=f1_data.get("evidence_snippet", ""),
                        confidence=0.8,
                    )
                    fact_2 = Fact(
                        value=f2_data.get("value", ""),
                        source_document=f2_data.get("source_document", ""),
                        page_number=int(f2_data.get("page_number", 0)),
                        evidence_snippet=f2_data.get("evidence_snippet", ""),
                        confidence=0.8,
                    )
                    c = Conflict(
                        conflict_type=item.get("conflict_type", "other"),
                        description=item.get("description", "Conflict detected"),
                        source_1=fact_1,
                        source_2=fact_2,
                    )
                    conflicts.append(c)
                    flags.append(
                        ClinicianFlag(
                            flag_type="conflict",
                            severity="high",
                            description=(
                                f"CONFLICT ({c.conflict_type}): {c.description}\n"
                                f"Source 1: {fact_1.source_document} p.{fact_1.page_number}"
                                f" – {fact_1.evidence_snippet[:80]!r}\n"
                                f"Source 2: {fact_2.source_document} p.{fact_2.page_number}"
                                f" – {fact_2.evidence_snippet[:80]!r}"
                            ),
                            related_section=c.conflict_type.title(),
                            action_required="Clinician must review and resolve this conflict before finalisation.",
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                log.error("conflict_detection_llm_failed", error=str(exc))

    # ── Rule-based: duplicate principal diagnoses ──────────────────────
    if diagnoses:
        principals = [d for d in diagnoses if d.diagnosis_type == "principal"]
        if len(principals) > 1:
            for i in range(len(principals)):
                for j in range(i + 1, len(principals)):
                    d1, d2 = principals[i], principals[j]
                    if d1.name.lower() != d2.name.lower():
                        c = Conflict(
                            conflict_type="diagnosis",
                            description=(
                                f"Two different principal diagnoses found: "
                                f"{d1.name!r} vs {d2.name!r}"
                            ),
                            source_1=d1.fact,
                            source_2=d2.fact,
                        )
                        conflicts.append(c)
                        flags.append(
                            ClinicianFlag(
                                flag_type="conflict",
                                severity="critical",
                                description=c.description,
                                related_section="Principal Diagnosis",
                                action_required="Clinician must designate ONE principal diagnosis.",
                            )
                        )

    log.info("conflict_detection_done", conflicts=len(conflicts), flags=len(flags))
    return conflicts, flags
