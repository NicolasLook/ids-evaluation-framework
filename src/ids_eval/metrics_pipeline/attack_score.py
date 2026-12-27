from typing import Any

import numpy as np


def attack_score(y_proba: Any) -> np.ndarray:
    proba = np.asarray(y_proba, dtype=float)
    if proba.ndim > 1 and proba.shape[1] > 1:
        return proba[:, 1]
    return proba.ravel()
