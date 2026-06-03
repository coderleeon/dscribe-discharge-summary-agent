"""
Medication Extraction Tool.

Extracts admission and discharge medications from patient clinical notes.

Safety rules:
- Extract only explicitly documented medications.
- Do not infer doses, frequencies, or routes not stated.
- Classify as admission or discharge based on document section context.
"""

from __future__ import annotations

import structlog

from dscribe.llm_client import llm_complete_json
from dscribe.models import ExtractedDocument, Fact, Medication

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are a clinical data extractor for a hospital discharge summary system.

YOUR ONLY JOB: Extract EXPLICITLY DOCUMENTED medications from clinical notes.

CRITICAL SAFETY RULES:
1. Only extract medications that are explicitly listed in the text.
2. Do NOT infer dose, frequency, or route if not stated – use null for missing fields.
3. Classify each medication as "admission" or "discharge" based on the context:
   - "admission": found in admission medication list, home medication list, or medications \
on admission
   - "discharge": found in discharge medication list, medications at discharge, or new \
prescriptions at discharge
   - If unclear, use "unknown"
4. Include the exact verbatim evidence snippet.

Return ONLY valid JSON:
{
  "medications": [
    {
      "name": "Medication name as written",
      "dose": "Dose if stated, else null",
      "frequency": "Frequency if stated, else null",
      "route": "Route if stated, else null",
      "indication": "Indication if stated, else null",
      "timing": "admission" | "discharge" | "unknown",
      "evidence_snippet": "Verbatim text snippet",
      "page_number": <integer>,
      "source_document": "Document filename",
      "confidence": <0.0-1.0>
    }
  ]
}
"""


def extract_medications(
    documents: list[ExtractedDocument],
) -> tuple[list[Medication], list[Medication]]:
    """
    Extract admission and discharge medications from all documents.

    Returns:
        (admission_medications, discharge_medications)
    """
    admission: list[Medication] = []
    discharge: list[Medication] = []
    seen_admission: set[str] = set()
    seen_discharge: set[str] = set()

    for doc in documents:
        if not doc.has_content:
            continue

        log.info("extract_meds_start", doc=doc.document_name)

        chunk_size = 6000
        full_text = doc.full_text
        chunks = [
            full_text[i : i + chunk_size]
            for i in range(0, len(full_text), chunk_size)
        ]

        for chunk_idx, chunk in enumerate(chunks):
            try:
                user_prompt = (
                    f"Source document: {doc.document_name}\n"
                    f"Document type: {doc.document_type}\n\n"
                    f"Clinical text:\n{chunk}"
                )
                result = llm_complete_json(_SYSTEM_PROMPT, user_prompt)
                raw_list = result.get("medications", [])

                for item in raw_list:
                    name = (item.get("name") or "").strip()
                    if not name:
                        continue

                    timing = item.get("timing", "unknown")
                    key = f"{name.lower()}|{item.get('dose', '')}|{item.get('frequency', '')}"

                    fact = Fact(
                        value=name,
                        source_document=item.get("source_document", doc.document_name),
                        page_number=int(item.get("page_number", 0)),
                        evidence_snippet=item.get("evidence_snippet", ""),
                        confidence=float(item.get("confidence", 0.8)),
                    )
                    med = Medication(
                        name=name,
                        dose=item.get("dose"),
                        frequency=item.get("frequency"),
                        route=item.get("route"),
                        indication=item.get("indication"),
                        fact=fact,
                    )

                    if timing == "admission" and key not in seen_admission:
                        seen_admission.add(key)
                        admission.append(med)
                    elif timing == "discharge" and key not in seen_discharge:
                        seen_discharge.add(key)
                        discharge.append(med)
                    elif timing == "unknown":
                        # Add to both lists if not seen in either
                        if key not in seen_admission:
                            seen_admission.add(key)
                            admission.append(med)

            except Exception as exc:  # noqa: BLE001
                log.error(
                    "extract_meds_chunk_failed",
                    doc=doc.document_name,
                    chunk=chunk_idx,
                    error=str(exc),
                )

    log.info(
        "extract_meds_done",
        admission=len(admission),
        discharge=len(discharge),
    )
    return admission, discharge


_DEMOGRAPHICS_SYSTEM = """\
You are a clinical data extractor. Extract ONLY explicitly stated patient \
demographics from the provided clinical text.

RULES:
1. Do NOT guess or infer any field.
2. Use null for any field not explicitly present.
3. Include the exact verbatim evidence snippet for each field.

Return ONLY valid JSON:
{
  "patient_name": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "date_of_birth": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "patient_id": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "gender": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "address": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "phone": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "insurance": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "next_of_kin": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "attending_physician": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "admission_date": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "discharge_date": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null
}
"""


def extract_demographics_and_dates(
    documents: list[ExtractedDocument],
) -> dict:
    """Extract patient demographics, admission date, and discharge date."""
    from dscribe.models import Fact, PatientDemographics

    merged: dict = {}

    for doc in documents:
        if not doc.has_content:
            continue

        # Only scan first portion of each document (demographics are usually at top)
        text_slice = doc.full_text[:4000]

        try:
            user_prompt = (
                f"Source document: {doc.document_name}\n\nText:\n{text_slice}"
            )
            result = llm_complete_json(_DEMOGRAPHICS_SYSTEM, user_prompt)

            for field, data in result.items():
                if data and field not in merged:
                    merged[field] = {
                        **data,
                        "source_document": doc.document_name,
                        "confidence": 0.9,
                    }
        except Exception as exc:  # noqa: BLE001
            log.error("extract_demographics_failed", doc=doc.document_name, error=str(exc))

    def _to_fact(key: str) -> "Fact | None":
        data = merged.get(key)
        if not data:
            return None
        return Fact(
            value=data.get("value", ""),
            source_document=data.get("source_document", ""),
            page_number=int(data.get("page_number", 0)),
            evidence_snippet=data.get("evidence_snippet", ""),
            confidence=float(data.get("confidence", 0.8)),
        )

    demographics = PatientDemographics(
        patient_name=_to_fact("patient_name"),
        date_of_birth=_to_fact("date_of_birth"),
        patient_id=_to_fact("patient_id"),
        gender=_to_fact("gender"),
        address=_to_fact("address"),
        phone=_to_fact("phone"),
        insurance=_to_fact("insurance"),
        next_of_kin=_to_fact("next_of_kin"),
        attending_physician=_to_fact("attending_physician"),
    )

    return {
        "demographics": demographics,
        "admission_date": _to_fact("admission_date"),
        "discharge_date": _to_fact("discharge_date"),
    }


_CLINICAL_SYSTEM = """\
You are a clinical data extractor. Extract the following from clinical notes:

1. Hospital course summary (narrative summary of the patient's stay)
2. Procedures performed
3. Allergies
4. Follow-up instructions
5. Discharge condition

RULES:
1. Only extract explicitly documented information.
2. For each item include exact evidence snippet and page number.
3. Use null/empty list if not found.

Return ONLY valid JSON:
{
  "hospital_course": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null,
  "procedures": [
    {
      "name": "...",
      "procedure_date": "..." | null,
      "performing_provider": "..." | null,
      "evidence_snippet": "...",
      "page_number": 0
    }
  ],
  "allergies": [
    {"value": "...", "evidence_snippet": "...", "page_number": 0}
  ],
  "followup_instructions": [
    {"value": "...", "evidence_snippet": "...", "page_number": 0}
  ],
  "discharge_condition": {"value": "...", "evidence_snippet": "...", "page_number": 0} | null
}
"""


def extract_clinical_data(documents: list[ExtractedDocument]) -> dict:
    """Extract hospital course, procedures, allergies, follow-up, and discharge condition."""
    from dscribe.models import Fact, Procedure

    combined: dict = {
        "hospital_course": None,
        "procedures": [],
        "allergies": [],
        "followup_instructions": [],
        "discharge_condition": None,
    }

    for doc in documents:
        if not doc.has_content:
            continue

        # Use full document text, chunked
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
                result = llm_complete_json(_CLINICAL_SYSTEM, user_prompt)

                def _f(data: dict | None, src: str) -> "Fact | None":
                    if not data:
                        return None
                    return Fact(
                        value=data.get("value", ""),
                        source_document=src,
                        page_number=int(data.get("page_number", 0)),
                        evidence_snippet=data.get("evidence_snippet", ""),
                        confidence=0.85,
                    )

                if result.get("hospital_course") and combined["hospital_course"] is None:
                    combined["hospital_course"] = _f(result["hospital_course"], doc.document_name)

                if result.get("discharge_condition") and combined["discharge_condition"] is None:
                    combined["discharge_condition"] = _f(result["discharge_condition"], doc.document_name)

                for proc in result.get("procedures", []):
                    name = (proc.get("name") or "").strip()
                    if name:
                        combined["procedures"].append(
                            Procedure(
                                name=name,
                                procedure_date=proc.get("procedure_date"),
                                performing_provider=proc.get("performing_provider"),
                                fact=Fact(
                                    value=name,
                                    source_document=doc.document_name,
                                    page_number=int(proc.get("page_number", 0)),
                                    evidence_snippet=proc.get("evidence_snippet", ""),
                                    confidence=0.85,
                                ),
                            )
                        )

                for allergy in result.get("allergies", []):
                    val = (allergy.get("value") or "").strip()
                    if val:
                        combined["allergies"].append(
                            Fact(
                                value=val,
                                source_document=doc.document_name,
                                page_number=int(allergy.get("page_number", 0)),
                                evidence_snippet=allergy.get("evidence_snippet", ""),
                                confidence=0.9,
                            )
                        )

                for fi in result.get("followup_instructions", []):
                    val = (fi.get("value") or "").strip()
                    if val:
                        combined["followup_instructions"].append(
                            Fact(
                                value=val,
                                source_document=doc.document_name,
                                page_number=int(fi.get("page_number", 0)),
                                evidence_snippet=fi.get("evidence_snippet", ""),
                                confidence=0.85,
                            )
                        )

            except Exception as exc:  # noqa: BLE001
                log.error("extract_clinical_failed", doc=doc.document_name, error=str(exc))

    return combined
