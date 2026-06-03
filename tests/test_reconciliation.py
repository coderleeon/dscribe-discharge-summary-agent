"""Tests for medication reconciliation tool."""

from __future__ import annotations

from dscribe.models import Fact, Medication, MedicationChange
from dscribe.tools.reconciliation import reconcile_medications, _norm


def _med(name: str, dose: str = "", freq: str = "", route: str = "", page: int = 1) -> Medication:
    """Helper to create a Medication for tests."""
    return Medication(
        name=name,
        dose=dose or None,
        frequency=freq or None,
        route=route or None,
        fact=Fact(
            value=name,
            source_document="test_doc.pdf",
            page_number=page,
            evidence_snippet=f"Medication: {name} {dose} {freq}".strip(),
            confidence=0.95,
        ),
    )


class TestNorm:
    def test_lowercase(self) -> None:
        assert _norm("Metformin") == "metformin"

    def test_strips_whitespace(self) -> None:
        assert _norm("  metformin  ") == "metformin"

    def test_normalises_hyphens(self) -> None:
        assert _norm("co-amoxiclav") == "co amoxiclav"


class TestReconcileAdded:
    def test_added_medication_detected(self) -> None:
        admission = [_med("Metformin", "500mg", "BID")]
        discharge = [_med("Metformin", "500mg", "BID"), _med("Insulin Glargine", "20 units", "QHS")]

        changes, flags = reconcile_medications(admission, discharge)

        added = [c for c in changes if c.change_type == "added"]
        assert len(added) == 1
        assert added[0].medication_name == "Insulin Glargine"
        assert added[0].requires_reconciliation
        assert added[0].documented_reason is None

    def test_added_flag_generated(self) -> None:
        admission = []
        discharge = [_med("Lisinopril", "10mg", "daily")]

        changes, flags = reconcile_medications(admission, discharge)

        assert len(flags) >= 1
        flag = flags[0]
        assert flag.flag_type == "medication_reconciliation"
        assert "Lisinopril" in flag.description


class TestReconcileRemoved:
    def test_removed_medication_detected(self) -> None:
        admission = [_med("Metformin", "500mg", "BID"), _med("Amlodipine", "5mg", "daily")]
        discharge = [_med("Metformin", "500mg", "BID")]

        changes, flags = reconcile_medications(admission, discharge)

        removed = [c for c in changes if c.change_type == "removed"]
        assert len(removed) == 1
        assert removed[0].medication_name == "Amlodipine"
        assert removed[0].requires_reconciliation

    def test_removed_flag_severity_high(self) -> None:
        admission = [_med("Warfarin", "5mg", "daily")]
        discharge = []

        changes, flags = reconcile_medications(admission, discharge)
        assert any(f.severity == "high" for f in flags)


class TestReconcileChanged:
    def test_dose_change_detected(self) -> None:
        admission = [_med("Metformin", "500mg", "BID")]
        discharge = [_med("Metformin", "1000mg", "BID")]

        changes, flags = reconcile_medications(admission, discharge)

        dose_changes = [c for c in changes if c.change_type == "dose_changed"]
        assert len(dose_changes) == 1
        assert dose_changes[0].admission_value == "500mg"
        assert dose_changes[0].discharge_value == "1000mg"

    def test_frequency_change_detected(self) -> None:
        admission = [_med("Lisinopril", "10mg", "daily")]
        discharge = [_med("Lisinopril", "10mg", "twice daily")]

        changes, flags = reconcile_medications(admission, discharge)

        freq_changes = [c for c in changes if c.change_type == "frequency_changed"]
        assert len(freq_changes) == 1


class TestReconcileNoChanges:
    def test_identical_lists_no_changes(self) -> None:
        meds = [
            _med("Metformin", "500mg", "BID"),
            _med("Lisinopril", "10mg", "daily"),
        ]
        changes, flags = reconcile_medications(meds, meds)
        assert len(changes) == 0
        assert len(flags) == 0

    def test_empty_lists(self) -> None:
        changes, flags = reconcile_medications([], [])
        assert changes == []
        assert flags == []


class TestReconcilePartialMatch:
    def test_name_partial_match(self) -> None:
        """Partial name match should not generate added/removed changes."""
        admission = [_med("Aspirin (Enteric Coated)", "81mg", "daily")]
        discharge = [_med("Aspirin", "81mg", "daily")]

        changes, flags = reconcile_medications(admission, discharge)

        # Aspirin matches Aspirin (Enteric Coated) via partial match
        added = [c for c in changes if c.change_type == "added"]
        removed = [c for c in changes if c.change_type == "removed"]
        # Should not flag as added/removed since partial match found
        assert not any(c.medication_name.lower().startswith("aspirin") and c.change_type in ("added", "removed") for c in changes)
