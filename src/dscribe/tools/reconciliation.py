"""
Medication Reconciliation Tool.

Compares admission and discharge medication lists to detect changes.

Safety rules (from CLAUDE.md):
- Never infer reasons for medication changes.
- If a reason is not explicitly documented, flag for reconciliation.
- Never silently resolve medication discrepancies.
"""

from __future__ import annotations

import structlog

from dscribe.models import ClinicianFlag, Fact, Medication, MedicationChange

log = structlog.get_logger(__name__)

# Normalise medication name for comparison (lowercase, strip brand suffixes)
def _norm(name: str) -> str:
    return name.lower().strip().replace("-", " ").replace("  ", " ")


def _best_match(
    med_name: str, candidates: list[Medication]
) -> Medication | None:
    """Find best match for a medication name in a list."""
    target = _norm(med_name)
    for cand in candidates:
        if _norm(cand.name) == target:
            return cand
    # Partial match (name contains or is contained)
    for cand in candidates:
        cand_norm = _norm(cand.name)
        if target in cand_norm or cand_norm in target:
            return cand
    return None


def reconcile_medications(
    admission_meds: list[Medication],
    discharge_meds: list[Medication],
    source_documents: list[str] | None = None,
) -> tuple[list[MedicationChange], list[ClinicianFlag]]:
    """
    Compare admission vs. discharge medications and detect all changes.

    Returns:
        (changes, clinician_flags)

    Rules:
    - Added: in discharge but not in admission
    - Removed: in admission but not in discharge
    - Changed: same name, different dose/frequency/route
    - All changes without documented reason → requires_reconciliation = True
    - Never infer a reason
    """
    changes: list[MedicationChange] = []
    flags: list[ClinicianFlag] = []

    admission_names = [m.name for m in admission_meds]
    discharge_names = [m.name for m in discharge_meds]

    # Detect added medications (in discharge, not in admission)
    for d_med in discharge_meds:
        match = _best_match(d_med.name, admission_meds)
        if match is None:
            change = MedicationChange(
                medication_name=d_med.name,
                change_type="added",
                admission_value=None,
                discharge_value=f"{d_med.name} {d_med.dose or ''} {d_med.frequency or ''}".strip(),
                documented_reason=None,
                requires_reconciliation=True,
                flag_message=(
                    f"MEDICATION RECONCILIATION REQUIRED – "
                    f"{d_med.name!r} added at discharge with no documented reason"
                ),
                evidence=d_med.fact,
            )
            changes.append(change)
            flags.append(
                ClinicianFlag(
                    flag_type="medication_reconciliation",
                    severity="high",
                    description=(
                        f"Medication {d_med.name!r} added at discharge "
                        f"with no documented reason. "
                        f"Evidence: {d_med.fact.evidence_snippet!r}"
                    ),
                    related_section="Medication Changes",
                    action_required=(
                        "Clinician must document reason for adding "
                        f"{d_med.name} at discharge."
                    ),
                )
            )

    # Detect removed medications (in admission, not in discharge)
    for a_med in admission_meds:
        match = _best_match(a_med.name, discharge_meds)
        if match is None:
            change = MedicationChange(
                medication_name=a_med.name,
                change_type="removed",
                admission_value=f"{a_med.name} {a_med.dose or ''} {a_med.frequency or ''}".strip(),
                discharge_value=None,
                documented_reason=None,
                requires_reconciliation=True,
                flag_message=(
                    f"MEDICATION RECONCILIATION REQUIRED – "
                    f"{a_med.name!r} discontinued at discharge with no documented reason"
                ),
                evidence=a_med.fact,
            )
            changes.append(change)
            flags.append(
                ClinicianFlag(
                    flag_type="medication_reconciliation",
                    severity="high",
                    description=(
                        f"Medication {a_med.name!r} discontinued at discharge "
                        f"with no documented reason."
                    ),
                    related_section="Medication Changes",
                    action_required=(
                        f"Clinician must document reason for stopping {a_med.name}."
                    ),
                )
            )

    # Detect dose/frequency/route changes
    for a_med in admission_meds:
        d_med = _best_match(a_med.name, discharge_meds)
        if d_med is None:
            continue  # Already handled as removed

        dose_changed = (
            a_med.dose and d_med.dose and _norm(a_med.dose) != _norm(d_med.dose)
        )
        freq_changed = (
            a_med.frequency
            and d_med.frequency
            and _norm(a_med.frequency) != _norm(d_med.frequency)
        )
        route_changed = (
            a_med.route
            and d_med.route
            and _norm(a_med.route) != _norm(d_med.route)
        )

        for changed, ctype, a_val, d_val in [
            (dose_changed, "dose_changed", a_med.dose, d_med.dose),
            (freq_changed, "frequency_changed", a_med.frequency, d_med.frequency),
            (route_changed, "route_changed", a_med.route, d_med.route),
        ]:
            if changed:
                change = MedicationChange(
                    medication_name=a_med.name,
                    change_type=ctype,
                    admission_value=a_val,
                    discharge_value=d_val,
                    documented_reason=None,
                    requires_reconciliation=True,
                    flag_message=(
                        f"MEDICATION RECONCILIATION REQUIRED – "
                        f"{a_med.name!r} {ctype.replace('_', ' ')} "
                        f"from {a_val!r} to {d_val!r} with no documented reason"
                    ),
                    evidence=d_med.fact,
                )
                changes.append(change)
                flags.append(
                    ClinicianFlag(
                        flag_type="medication_reconciliation",
                        severity="medium",
                        description=(
                            f"{a_med.name} {ctype.replace('_', ' ')}: "
                            f"admission={a_val!r}, discharge={d_val!r}. "
                            f"No documented reason."
                        ),
                        related_section="Medication Changes",
                        action_required=(
                            f"Document reason for {ctype.replace('_', ' ')} of {a_med.name}."
                        ),
                    )
                )

    log.info(
        "reconciliation_done",
        changes=len(changes),
        flags=len(flags),
    )
    return changes, flags
