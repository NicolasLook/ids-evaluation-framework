from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ids_eval.dto.explanation_context import ExplanationContext
from ids_eval.dto.explanation_result import ExplanationResult, attribution_tables
from ids_eval.interface.abstract_explainer import AbstractExplainer


class PermutationShap(AbstractExplainer):
    DEFAULT_MAX_EVALS = 500

    def __init__(self) -> None:
        super().__init__()
        self.explainer: Any = None
        self.max_evals: int = self.DEFAULT_MAX_EVALS
        self.batch_size: int | str = "auto"
        self.seed: int | None = None
        self._numpy_random_state: Any = None

    @property
    def name(self) -> str:
        return "Permutation SHAP"

    def _explainer_configure(self, params: dict[str, Any]) -> None:
        self.max_evals = int(params.get("max_evals", self.DEFAULT_MAX_EVALS))
        if self.max_evals <= 0:
            raise ValueError("max_evals must be > 0")
        batch_size = params.get("batch_size", "auto")
        if batch_size != "auto" and int(batch_size) <= 0:
            raise ValueError("batch_size must be > 0 or 'auto'")
        self.batch_size = batch_size if batch_size == "auto" else int(batch_size)
        self.seed = params.get("seed")

    def _explainer_deploy(self, context: ExplanationContext) -> None:
        import shap

        masker = shap.maskers.Independent(context.background.to_numpy(), max_samples=len(context.background))
        self._numpy_random_state = np.random.get_state()
        self.explainer = shap.PermutationExplainer(
            context.predict_fn,
            masker,
            feature_names=list(context.feature_names),
            seed=self.seed if self.seed is not None else context.run.seed,
        )

    def _explainer_explain(self, context: ExplanationContext, x: pd.DataFrame) -> ExplanationResult:
        max_evals = max(self.max_evals, 2 * x.shape[1] + 1)
        explanation = self.explainer(x.to_numpy(), max_evals=max_evals, batch_size=self.batch_size, silent=True)
        return ExplanationResult(
            explainer=self.name,
            tables=attribution_tables(
                np.asarray(explanation.values, dtype=float).reshape(x.shape),
                np.asarray(explanation.base_values, dtype=float).reshape(len(x)),
                row_index=x.index,
                feature_names=context.feature_names,
            ),
            metadata={"max_evals": max_evals, "background_size": len(context.background)},
        )

    def _explainer_release(self) -> None:
        self.explainer = None
        if self._numpy_random_state is not None:
            np.random.set_state(self._numpy_random_state)
            self._numpy_random_state = None
