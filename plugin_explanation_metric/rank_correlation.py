from typing import Any

import numpy as np

from ids_eval.explainer_pipeline import explanation_metrics
from ids_eval.interface.abstract_explanation_metric import AbstractExplanationMetric


class RankCorrelation(AbstractExplanationMetric):
    @property
    def name(self) -> str:
        return "rank_correlation"

    def _explanation_metric_pair_panels(self) -> dict[str, str]:
        return {"rank_correlation_mean": "Attribution Rank Correlation"}

    def _explanation_metric_pair(self, attributions_a: np.ndarray, attributions_b: np.ndarray) -> dict[str, Any]:
        correlation = explanation_metrics.rank_correlation(attributions_a, attributions_b)
        defined = correlation[~np.isnan(correlation)]
        return {
            "n_unranked": len(correlation) - len(defined),
            "rank_correlation_mean": float(defined.mean()) if len(defined) else float("nan"),
            "rank_correlation_median": float(np.median(defined)) if len(defined) else float("nan"),
        }
