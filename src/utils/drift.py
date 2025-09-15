"""Utilities for detecting feature drift."""

from __future__ import annotations

import logging
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)


def check_drift(
    current: pd.DataFrame,
    training_stats: Dict[str, Dict[str, float]],
    threshold: float = 0.1,
) -> bool:
    """Compare current feature means against training statistics.

    Parameters
    ----------
    current:
        DataFrame with the latest feature values.
    training_stats:
        Mapping of feature name to a dictionary with ``mean`` and ``std`` from
        the training data.
    threshold:
        Number of standard deviations allowed before flagging drift.

    Returns
    -------
    bool
        ``True`` if drift was detected for any feature.
    """

    drift_detected = False
    for feature, stats in training_stats.items():
        if feature not in current:
            continue
        current_mean = current[feature].mean()
        if abs(current_mean - stats["mean"]) > threshold * stats["std"]:
            logger.warning(
                "Possible drift detected for %s: train_mean=%.3f current_mean=%.3f",
                feature,
                stats["mean"],
                current_mean,
            )
            drift_detected = True
    return drift_detected

