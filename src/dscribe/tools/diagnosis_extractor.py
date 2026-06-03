"""
Diagnosis Extraction Tool.

Extracts ONLY explicitly documented diagnoses from patient clinical notes.

Safety rules:
- Never infer diagnoses from symptoms, lab values, or context.
- Only extract diagnoses explicitly stated as diagnoses in the source.
- Include exact evidence snippet and page number for every finding.
"""

from __future__ import annotations

import structlog

from dscribe.llm_client import llm_complete_json
from dscribe.models import Diagnosis, ExtractedDocument, Fact

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are a clinical data extractor for a hospital discharge summary system.

YOUR ONLY JOB: Extract EXPLICITLY DOCUMENTED diagnoses from clinical notes.

CRITICAL SAFETY RULES (non-negotiable):
1. NEVER infer, guess, or derive diagnoses. Only extract diagnoses that are \
EXPLICITLY stated as diagnoses in the text.
2. If a condition is mentioned as a symptom, risk factor, or history, do NOT \
list it as a diagnosis unless the note explicitly calls it a diagnosis.
3. Every extracted diagnosis MUST have a direct verbatim evidence snippet from \
the text.
4. Classify as "principal" only if the note clearly designates a primary/principal diagnosis.
5. All others are "secondary".
6. If NO explicit diagnoses are found, return an empty list.

Return ONLY valid JSON in this exact schema:
{
  "diagnoses": [
    {
      "name": "Full diagnosis name as written",
      "diagnosis_type": "principal" | "secondary",
      "evidence_snippet": "Verbatim text from the note supporting this diagnosis",
      "page_number": <integer>,
      "source_document": "Document filename",
      "confidence": <0.0-1.0>,
      "icd_code": "<code if explicitly stated, else null>"
    }
  ]
}
"""


def extract_diagnoses(documents: list[ExtractedDocument]) -> list[Diagnosis]:
    """
    Extract all explicitly documented diagnoses from a list of documents.

    Returns a deduplicated list of Diagnosis objects with evidence.
    """
    diagnoses: list[Diagnosis] = []
    seen: set[str] = set()

    for doc in documents:
        if not doc.has_content:
            log.warning("skip_empty_doc", doc=doc.document_name)
            continue

        log.info("extract_diagnoses_start", doc=doc.document_name, pages=doc.extracted_pages)

        # Send text in chunks to avoid token limits (max ~8000 chars per call)
        chunk_size = 6000
        full_text = doc.full_text
        chunks = [
            full_text[i : i + chunk_size]
            for i in range(0, len(full_text), chunk_size)
        ]

        for chunk_idx, chunk in enumerate(chunks):
            try:
                user_prompt = (
                    f"Source document: {doc.document_name}\n\n"
                    f"Clinical text:\n{chunk}"
                )
                result = llm_complete_json(_SYSTEM_PROMPT, user_prompt)
                raw_list = result.get("diagnoses", [])

                for item in raw_list:
                    name = (item.get("name") or "").strip()
                    if not name:
                        continue

                    # Deduplicate by normalised name
                    key = name.lower().strip()
                    if key in seen:
                        continue
                    seen.add(key)

                    fact = Fact(
                        value=name,
                        source_document=item.get("source_document", doc.document_name),
                        page_number=int(item.get("page_number", 0)),
                        evidence_snippet=item.get("evidence_snippet", ""),
                        confidence=float(item.get("confidence", 0.8)),
                    )
                    diagnoses.append(
                        Diagnosis(
                            name=name,
                            diagnosis_type=item.get("diagnosis_type", "secondary"),
                            fact=fact,
                            icd_code=item.get("icd_code"),
                        )
                    )

            except Exception as exc:  # noqa: BLE001
                log.error(
                    "extract_diagnoses_chunk_failed",
                    doc=doc.document_name,
                    chunk=chunk_idx,
                    error=str(exc),
                )

    log.info("extract_diagnoses_done", total=len(diagnoses))
    return diagnoses
