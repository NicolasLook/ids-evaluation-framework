from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

CLEAN = "clean"


@dataclass(frozen=True)
class ExplainedVariant:
    name: str
    eps: float | None
    explainer: str
    attributions: pd.DataFrame
    rows: pd.DataFrame
