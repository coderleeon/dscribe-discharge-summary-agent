"""
Drug Interaction Mock Tool.

Simulates checking an external drug interaction database for adverse interactions
between discharge medications.
"""

from __future__ import annotations

import structlog

from dscribe.models import ClinicianFlag, Medication

log = structlog.get_logger(__name__)

# A simple mock database of severe interactions.
# Keys are sets of lowercase medication names.
_MOCK_INTERACTIONS = [
    (
        {"lisinopril", "potassium"},
        "Severe hyperkalemia risk when ACE inhibitors are combined with potassium supplements.",
    ),
    (
        {"ciprofloxacin", "tizanidine"},
        "Coadministration contraindicated. Ciprofloxacin significantly increases tizanidine plasma concentrations, risking severe hypotension and sedation.",
    ),
    (
        {"warfarin", "amiodarone"},
        "Amiodarone significantly increases warfarin exposure and bleeding risk. Close INR monitoring required.",
    ),
]

def check_drug_interactions(medications: list[Medication]) -> list[ClinicianFlag]:
    """
    Check for drug interactions among the provided medications.

    Returns:
        List of ClinicianFlag for any detected interactions.
    """
    flags: list[ClinicianFlag] = []
    med_names = {med.name.lower().strip() for med in medications if med.name}
    
    log.info("check_drug_interactions_start", count=len(med_names))

    for interaction_set, warning in _MOCK_INTERACTIONS:
        if interaction_set.issubset(med_names):
            drugs = " and ".join(sorted(list(interaction_set))).title()
            flags.append(
                ClinicianFlag(
                    flag_type="safety_concern",
                    severity="critical",
                    description=f"DRUG INTERACTION ({drugs}): {warning}",
                    related_section="Discharge Medications",
                    action_required=f"Clinician must review coadministration of {drugs}.",
                )
            )

    log.info("check_drug_interactions_done", interactions_found=len(flags))
    return flags
