from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ids_eval.interface.abstract_ids_connector import AbstractIDSConnector

PredictFn = Callable[[pd.DataFrame | np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ExplanationRunInfo:
    run_id: str
    model_plugin: str
    dataset_index: int | str
    fold: int | None
    attack_name: str | None
    output_dir: Path
    seed: int
    attack_eps: float | None = None


@dataclass(frozen=True)
class ExplanationContext:
    predict_fn: PredictFn
    feature_names: tuple[str, ...]
    run: ExplanationRunInfo
    background: pd.DataFrame
    x_train: pd.DataFrame
    y_train: pd.Series
    model_handle: AbstractIDSConnector
