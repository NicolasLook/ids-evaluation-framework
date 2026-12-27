from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ids_eval.dto.explanation_analysis import ExplainedVariant


class AbstractExplanationMetric(ABC):
    def __init__(self) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)
        self.top_k: int = 10
        self._params: dict[str, Any] = {}

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    def prepare(self, top_k: int = 10, params: dict[str, Any] | None = None) -> None:
        self.top_k = top_k
        self._params = dict(params or {})
        try:
            self._explanation_metric_prepare(self._params)
        except Exception as e:
            self.logger.error(f"Invalid parameters for explanation metric {self.name}: {e}")
            raise ValueError(f"Invalid parameters for explanation metric {self.name}: {e}") from e

    def _explanation_metric_prepare(self, params: dict[str, Any]) -> None:
        pass

    def _explanation_metric_pair_panels(self) -> dict[str, str]:
        return {}

    def _explanation_metric_variant(self, variant: ExplainedVariant) -> list[dict[str, Any]]:
        return []

    def _explanation_metric_pair(self, attributions_a: np.ndarray, attributions_b: np.ndarray) -> dict[str, Any]:
        return {}

    def _explanation_metric_visualize(self, table: pd.DataFrame, variants: list[str], output_dir: Path) -> None:
        pass
