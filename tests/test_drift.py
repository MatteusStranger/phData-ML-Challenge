"""Tests for drift detection utilities."""

import pandas as pd
from src.utils.drift import check_drift

def test_check_drift_triggers_true_and_warning(caplog):
    current = pd.DataFrame({"f1":[100, 101, 99]})
    stats = {"f1": {"mean": 10.0, "std": 1.0}}
    caplog.set_level("WARNING")
    detected = check_drift(current, stats, threshold=1.0)
    assert detected is True
    assert any("Possible drift detected" in rec.message for rec in caplog.records)