from __future__ import annotations

import numpy as np
import pandas as pd

ROUNDING_TOLERANCE = 1e-12


def importance(attributions: np.ndarray) -> np.ndarray:
    if len(attributions) == 0:
        return np.zeros(attributions.shape[1])
    return np.abs(attributions).mean(axis=0)


def importance_shares(attributions: np.ndarray) -> np.ndarray:
    values = importance(attributions)
    total = values.sum()
    if total <= 0:
        return np.zeros_like(values)
    return values / total


def rank_correlation(attributions_a: np.ndarray, attributions_b: np.ndarray) -> np.ndarray:
    return _ranks(np.abs(attributions_a)).corrwith(_ranks(np.abs(attributions_b)), axis=1).clip(-1.0, 1.0).to_numpy()


def _ranks(values: np.ndarray) -> pd.DataFrame:
    negligible = values <= ROUNDING_TOLERANCE * values.max(axis=1, keepdims=True, initial=0.0)
    return pd.DataFrame(np.where(negligible, 0.0, values)).rank(axis=1)
