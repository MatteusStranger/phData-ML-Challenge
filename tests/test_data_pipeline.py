"""Tests for data loading and preprocessing utilities."""

from src.data.data_pipeline import load_and_merge_data, preprocess_data


def test_preprocess_shapes() -> None:
    df = load_and_merge_data()
    X, y = preprocess_data(df)
    assert len(X) == len(y)
    assert 'price' not in X.columns
    assert not X.isna().any().any()
