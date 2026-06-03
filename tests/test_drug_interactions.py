"""Tests for drug interaction tool."""

from __future__ import annotations

from dscribe.models import Fact, Medication
from dscribe.tools.drug_interactions import check_drug_interactions


def _med(name: str) -> Medication:
    """Helper to create a Medication for tests."""
    return Medication(
        name=name,
        dose=None,
        frequency=None,
        route=None,
        fact=Fact(
            value=name,
            source_document="test_doc.pdf",
            page_number=1,
            evidence_snippet=f"Medication: {name}",
            confidence=0.95,
        ),
    )


def test_no_interactions():
    meds = [_med("Aspirin"), _med("Metformin")]
    flags = check_drug_interactions(meds)
    assert len(flags) == 0


def test_lisinopril_potassium_interaction():
    meds = [_med("Lisinopril"), _med("Potassium"), _med("Aspirin")]
    flags = check_drug_interactions(meds)
    assert len(flags) == 1
    assert "DRUG INTERACTION" in flags[0].description
    assert flags[0].severity == "critical"
    assert "Lisinopril And Potassium" in flags[0].description


def test_ciprofloxacin_tizanidine_interaction():
    meds = [_med("ciprofloxacin"), _med("tizanidine")]
    flags = check_drug_interactions(meds)
    assert len(flags) == 1
    assert "DRUG INTERACTION" in flags[0].description
    assert flags[0].severity == "critical"


def test_case_insensitivity():
    meds = [_med("WARFARIN"), _med("Amiodarone")]
    flags = check_drug_interactions(meds)
    assert len(flags) == 1
    assert "DRUG INTERACTION" in flags[0].description


def test_multiple_interactions():
    meds = [_med("lisinopril"), _med("potassium"), _med("ciprofloxacin"), _med("tizanidine")]
    flags = check_drug_interactions(meds)
    assert len(flags) == 2
