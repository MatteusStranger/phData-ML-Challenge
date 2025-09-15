"""Data loading and preprocessing utilities."""
from __future__ import annotations

from typing import Tuple

import pandas as pd

SALES_PATH = "data/kc_house_data.csv"
DEMOGRAPHICS_PATH = "data/zipcode_demographics.csv"

# Subset of columns from sales data used for modelling
SALES_COLUMNS = [
    "price",
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "sqft_above",
    "sqft_basement",
    "zipcode",
]

# Demographic features to add during merge
DEMO_COLUMNS = ["zipcode", "ppltn_qty", "medn_hshld_incm_amt"]


def load_and_merge_data(
    sales_path: str = SALES_PATH, demo_path: str = DEMOGRAPHICS_PATH
) -> pd.DataFrame:
    """Load home sales and demographic data and merge on ``zipcode``.

    Parameters
    ----------
    sales_path: str
        Path to ``kc_house_data.csv``.
    demo_path: str
        Path to ``zipcode_demographics.csv``.

    Returns
    -------
    pd.DataFrame
        Combined dataframe containing both sales information and the selected
        demographic columns.
    """

    sales_df = pd.read_csv(sales_path, usecols=SALES_COLUMNS, dtype={"zipcode": str})
    demo_df = pd.read_csv(demo_path, usecols=DEMO_COLUMNS, dtype={"zipcode": str})

    merged = sales_df.merge(demo_df, how="left", on="zipcode")
    return merged


def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare dataframe for modelling.

    The function removes the ``price`` column from ``df`` and returns it as the
    target variable ``y``. It also drops the ``zipcode`` column (after the merge
    we rely on the demographic information instead) and fills any missing values
    using the column median.

    Parameters
    ----------
    df: pd.DataFrame
        Dataframe returned by :func:`load_and_merge_data`.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        Features dataframe ``X`` and target series ``y``.
    """

    df = df.copy()
    y = df.pop("price")
    df = df.drop(columns="zipcode")
    df = df.fillna(df.median(numeric_only=True))
    return df, y
