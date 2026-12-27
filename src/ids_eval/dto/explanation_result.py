from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

OUTPUT_LEVEL = "output"
ATTACK_OUTPUT = "attack"


@dataclass
class ExplanationResult:
    explainer: str
    tables: dict[str, pd.DataFrame]
    metadata: dict[str, Any] = field(default_factory=dict)


def attribution_tables(
    values: np.ndarray, base_values: np.ndarray, row_index: pd.Index, feature_names: tuple[str, ...]
) -> dict[str, pd.DataFrame]:
    expected = (len(row_index), len(feature_names))
    if values.shape != expected or base_values.shape != expected[:1]:
        raise ValueError(
            f"values and base_values have shapes {values.shape} and {base_values.shape}, "
            f"expected {expected} and {expected[:1]}."
        )
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(base_values))):
        raise ValueError("Attributions contain NaN or infinite values.")

    attributions = pd.DataFrame(values, index=row_index, columns=list(feature_names))
    output = pd.Index([ATTACK_OUTPUT] * len(row_index), name=OUTPUT_LEVEL)
    return {
        "attributions": attributions.set_index(output, append=True),
        "base_values": pd.DataFrame({ATTACK_OUTPUT: base_values}, index=row_index),
    }
