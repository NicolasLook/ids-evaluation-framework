from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from ids_eval.dto.explanation_context import ExplanationContext
from ids_eval.dto.explanation_result import ExplanationResult, attribution_tables
from ids_eval.interface.abstract_explainer import (
    AbstractExplainer,
    ExplainerNotApplicableError,
)


class ModelOutput(Enum):
    PROBABILITY = "probability"
    RAW = "raw"


class FeaturePerturbation(Enum):
    INTERVENTIONAL = "interventional"
    TREE_PATH_DEPENDENT = "tree_path_dependent"


class TreeShap(AbstractExplainer):
    """
    Params:
    - model_output: "probability" (default) explains the attack probability, the same quantity as
      the black-box explainers. "raw" explains the model's own output, e.g. log-odds for XGBoost.
    - feature_perturbation: "interventional" (default) uses the background rows of the run,
      "tree_path_dependent" uses the training distribution stored in the trees and needs "raw".
    - check_tolerance: largest allowed gap between base value + contributions and the attack
      score of detect() (default 1e-3).
    """

    DEFAULT_CHECK_TOLERANCE = 1e-3
    ATTACK_CLASS_POSITION = 1

    def __init__(self) -> None:
        super().__init__()
        self.explainer: Any = None
        self.model_output = ModelOutput.PROBABILITY
        self.feature_perturbation = FeaturePerturbation.INTERVENTIONAL
        self.check_tolerance: float = self.DEFAULT_CHECK_TOLERANCE

    @property
    def name(self) -> str:
        return "Tree SHAP"

    def _explainer_configure(self, params: dict[str, Any]) -> None:
        model_output = ModelOutput(params.get("model_output", "probability"))
        feature_perturbation = FeaturePerturbation(
            params.get("feature_perturbation", "interventional")
        )
        if (
            model_output is ModelOutput.PROBABILITY
            and feature_perturbation is not FeaturePerturbation.INTERVENTIONAL
        ):
            raise ValueError(
                "model_output 'probability' needs feature_perturbation 'interventional'"
            )
        check_tolerance = float(
            params.get("check_tolerance", self.DEFAULT_CHECK_TOLERANCE)
        )
        if check_tolerance <= 0:
            raise ValueError("check_tolerance must be > 0")

        self.model_output = model_output
        self.feature_perturbation = feature_perturbation
        self.check_tolerance = check_tolerance

    def _explainer_deploy(self, context: ExplanationContext) -> None:
        import shap
        from shap.utils._exceptions import InvalidModelError

        model = context.model_handle.native_model()
        if model is None:
            raise ExplainerNotApplicableError(
                f"{type(context.model_handle).__name__} does not expose a model via native_model()."
            )

        uses_background = (
            self.feature_perturbation is FeaturePerturbation.INTERVENTIONAL
        )
        try:
            self.explainer = shap.TreeExplainer(
                model,
                data=context.background.to_numpy() if uses_background else None,
                feature_perturbation=self.feature_perturbation.value,
                model_output=self.model_output.value,
                feature_names=list(context.feature_names),
            )
        except InvalidModelError as e:
            raise ExplainerNotApplicableError(
                f"{type(model).__name__} is not a tree model shap.TreeExplainer supports."
            ) from e

    def _explainer_explain(
        self, context: ExplanationContext, x: pd.DataFrame
    ) -> ExplanationResult:
        explanation = self.explainer(x.to_numpy())
        values = self._attack_output(
            np.asarray(explanation.values, dtype=float), axis=2
        )
        base_values = np.asarray(explanation.base_values, dtype=float)
        if base_values.ndim == 0:
            base_values = np.full(len(x), float(base_values))
        base_values = self._attack_output(base_values, axis=1)

        score = context.predict_fn(x).reshape(len(x))
        max_gap = float(np.max(np.abs(base_values + values.sum(axis=1) - score)))
        is_consistent = max_gap <= self.check_tolerance
        if self.model_output is ModelOutput.PROBABILITY and not is_consistent:
            raise ValueError(
                f"Base value + contributions differ from the attack score of detect() by up to "
                f"{max_gap} (tolerance {self.check_tolerance}). native_model() is not the "
                f"function detect() computes, e.g. because of preprocessing inside the connector "
                f"or a different class order."
            )

        metadata: dict[str, Any] = {
            "model_output": self.model_output.value,
            "feature_perturbation": self.feature_perturbation.value,
            "max_gap_to_detect": max_gap,
            "matches_detect": is_consistent,
        }
        if self.feature_perturbation is FeaturePerturbation.INTERVENTIONAL:
            metadata["background_size"] = len(context.background)

        return ExplanationResult(
            explainer=self.name,
            tables=attribution_tables(
                values,
                base_values,
                row_index=x.index,
                feature_names=context.feature_names,
            ),
            metadata=metadata,
        )

    def _explainer_release(self) -> None:
        self.explainer = None

    def _attack_output(self, array: np.ndarray, axis: int) -> np.ndarray:
        if array.ndim <= axis:
            return array
        n_outputs = array.shape[axis]
        if n_outputs == 1:
            return np.squeeze(array, axis=axis)
        if n_outputs == 2:
            return np.take(array, self.ATTACK_CLASS_POSITION, axis=axis)
        raise ValueError(
            f"Model has {n_outputs} outputs, only binary models are supported."
        )
