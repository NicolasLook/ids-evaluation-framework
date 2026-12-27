from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from ids_eval.dto.explanation_context import ExplanationContext
from ids_eval.dto.explanation_result import ExplanationResult


class ExplainerNotApplicableError(Exception):
    pass


class AbstractExplainer(ABC):
    def __init__(self) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)
        self.is_deployed: bool = False
        self._params: dict[str, Any] = {}

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    def configure(self, params: dict[str, Any] | None = None) -> None:
        self._params = dict(params or {})
        try:
            self._explainer_configure(self._params)
        except Exception as e:
            self.logger.error(f"Invalid parameters for explainer {self.name}: {e}")
            raise ValueError(f"Invalid parameters for explainer {self.name}: {e}") from e

    def deploy(self, context: ExplanationContext) -> None:
        try:
            self._explainer_deploy(context)
        except ExplainerNotApplicableError:
            raise
        except Exception as e:
            self.logger.error(f"Error in explainer deployment: {e}")
            self.logger.exception(e)
            raise RuntimeError(f"Error in deployment of explainer {self.name}") from e
        self.is_deployed = True
        self.logger.info(f"Deployed {self.name} for run '{context.run.run_id}'")

    def explain(self, context: ExplanationContext, x: pd.DataFrame) -> ExplanationResult:
        if not self.is_deployed:
            raise RuntimeError(f"Explainer {self.name} has not been deployed. Call deploy() first.")

        self.logger.info(f"Explaining {len(x)} rows with {self.name}")
        start = time.perf_counter()
        try:
            result = self._explainer_explain(context, x)
        except Exception as e:
            self.logger.error(f"Error in explanation: {e}")
            self.logger.exception(e)
            raise RuntimeError(f"Error in explanation with explainer {self.name}") from e
        runtime = time.perf_counter() - start

        result.metadata.setdefault("params", dict(self._params))
        result.metadata.setdefault("runtime_seconds", runtime)
        self.logger.info(f"{self.name} finished in {runtime:.2f} s")
        return result

    def release(self) -> None:
        self.is_deployed = False
        self._explainer_release()

    def _explainer_configure(self, params: dict[str, Any]) -> None:
        pass

    @abstractmethod
    def _explainer_deploy(self, context: ExplanationContext) -> None:
        pass

    @abstractmethod
    def _explainer_explain(self, context: ExplanationContext, x: pd.DataFrame) -> ExplanationResult:
        pass

    def _explainer_release(self) -> None:
        pass
