import pandas as pd
import pytest
from src.api import model_loader


def test_prepare_features_raises_for_unknown_zipcode():
    with pytest.raises(KeyError):
        model_loader.prepare_features({"zipcode": "00000"})


def test_prepare_features_returns_dataframe(monkeypatch):
    # montar demo_df e model_features controlados
    demo = pd.DataFrame({
        "zipcode": ["12345"],
        "ppltn_qty": [100],
        "medn_hshld_incm_amt": [50000],
    }).set_index("zipcode")
    monkeypatch.setattr(model_loader, "demo_df", demo)
    monkeypatch.setattr(
        model_loader,
        "model_features",
        ["ppltn_qty", "medn_hshld_incm_amt", "bedrooms"],
    )
    df = model_loader.prepare_features({"zipcode": "12345", "bedrooms": 3})
    assert list(df.columns) == model_loader.model_features
    assert df.shape == (1, 3)


def test_prepare_features_missing_field_uses_stats(monkeypatch):
    demo = pd.DataFrame({
        "zipcode": ["12345"],
        "ppltn_qty": [100],
        "medn_hshld_incm_amt": [50000],
    }).set_index("zipcode")
    monkeypatch.setattr(model_loader, "demo_df", demo)
    monkeypatch.setattr(
        model_loader,
        "model_features",
        ["ppltn_qty", "medn_hshld_incm_amt", "bedrooms"],
    )
    monkeypatch.setattr(
        model_loader,
        "feature_stats",
        {
            "ppltn_qty": {"mean": 100, "median": 100},
            "medn_hshld_incm_amt": {"mean": 50000, "median": 50000},
            "bedrooms": {"mean": 2, "median": 1},
        },
    )
    df = model_loader.prepare_features({"zipcode": "12345"})
    assert df.loc[0, "bedrooms"] == 1

