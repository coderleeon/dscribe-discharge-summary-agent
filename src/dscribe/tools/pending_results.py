"""
Pending Results Tool.

Detects laboratory tests, cultures, imaging, and other results that were
still pending at the time of discharge.

Safety rule: Pending results must remain pending – never generate estimated
or likely values.
"""

from __future__ import annotations

import structlog

from dscribe.llm_client import llm_complete_json
from dscribe.models import ClinicianFlag, ExtractedDocument, Fact, PendingResult

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are a clinical data extractor. Identify all PENDING laboratory tests, \
cultures, imaging studies, or other results mentioned in clinical notes.

A result is PENDING if the note says:
- "pending", "awaiting", "sent", "ordered", "not yet resulted", "results pending", \
"follow up", "to follow", "NGTD" (no growth to date), or similar language indicating \
the result is not yet available.

CRITICAL RULES:
1. NEVER estimate or guess the result value.
2. Only report results explicitly described as pending/outstanding.
3. Include the verbatim evidence.

Return ONLY valid JSON:
{
  "pending_results": [
    {
      "result_type": "lab" | "culture" | "imaging" | "pathology" | "other",
      "description": "What is pending (e.g., 'Blood culture sensitivity results')",
      "expected_date": "Date if mentioned, else null",
      "clinical_significance": "Why this matters clinically if stated, else null",
      "evidence_snippet": "Verbatim text snippet",
      "page_number": <integer>,
      "source_document": "Document filename"
    }
  ]
}
"""


def detect_pending_results(
    documents: list[ExtractedDocument],
) -> tuple[list[PendingResult], list[ClinicianFlag]]:
    """
    Detect all pending results across all patient documents.

    Returns:
        (pending_results, clinician_flags)
    """
    results: list[PendingResult] = []
    flags: list[ClinicianFlag] = []
    seen: set[str] = set()

    for doc in documents:
        if not doc.has_content:
            continue

        log.info("detect_pending_start", doc=doc.document_name)

        chunk_size = 7000
        full_text = doc.full_text
        chunks = [
            full_text[i : i + chunk_size]
            for i in range(0, len(full_text), chunk_size)
        ]

        for chunk in chunks:
            try:
                user_prompt = (
                    f"Source document: {doc.document_name}\n\nText:\n{chunk}"
                )
                result = llm_complete_json(_SYSTEM_PROMPT, user_prompt)

                for item in result.get("pending_results", []):
                    desc = (item.get("description") or "").strip()
                    if not desc:
                        continue

                    key = desc.lower()
                    if key in seen:
                        continue
                    seen.add(key)

                    fact = Fact(
                        value=desc,
                        source_document=item.get("source_document", doc.document_name),
                        page_number=int(item.get("page_number", 0)),
                        evidence_snippet=item.get("evidence_snippet", ""),
                        confidence=0.85,
                    )
                    pending = PendingResult(
                        result_type=item.get("result_type", "other"),
                        description=desc,
                        expected_date=item.get("expected_date"),
                        clinical_significance=item.get("clinical_significance"),
                        fact=fact,
                    )
                    results.append(pending)

                    severity = (
                        "critical"
                        if pending.result_type in ("culture", "pathology")
                        else "high"
                    )
                    flags.append(
                        ClinicianFlag(
                            flag_type="pending_result",
                            severity=severity,
                            description=(
                                f"Pending {pending.result_type}: {pending.description}. "
                                f"Evidence: {fact.evidence_snippet[:100]!r}"
                            ),
                            related_section="Pending Results",
                            action_required=(
                                f"Clinician must follow up on pending {pending.result_type}: "
                                f"{pending.description}."
                                + (
                                    f" Expected: {pending.expected_date}"
                                    if pending.expected_date
                                    else ""
                                )
                            ),
                        )
                    )

            except Exception as exc:  # noqa: BLE001
                log.error("detect_pending_failed", doc=doc.document_name, error=str(exc))

    log.info("detect_pending_done", total=len(results))
    return results, flags
