from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ids_eval.dto.explanation_analysis import CLEAN, ExplainedVariant
from ids_eval.enumeration.internal_label import TargetLabel
from ids_eval.explainer_pipeline import explanation_metrics
from ids_eval.explainer_pipeline import explanation_visualizer as plots
from ids_eval.interface.abstract_explanation_metric import AbstractExplanationMetric


class ImportanceShare(AbstractExplanationMetric):
    @property
    def name(self) -> str:
        return "global_importance"

    def _explanation_metric_variant(self, variant: ExplainedVariant) -> list[dict[str, Any]]:
        table = variant.attributions
        is_attack = (variant.rows["y_true"] != TargetLabel.BENIGN.value).to_numpy()
        records = []
        for subset, mask in (("all", np.ones(len(table), dtype=bool)), ("attacks", is_attack)):
            if not mask.any():
                continue
            values = table.to_numpy()[mask]
            mean_abs = explanation_metrics.importance(values)
            shares = explanation_metrics.importance_shares(values)
            ranks = pd.Series(shares).rank(ascending=False, method="first").astype(int)
            for position, feature in enumerate(table.columns):
                records.append(
                    {
                        "subset": subset,
                        "n_rows": int(mask.sum()),
                        "feature": feature,
                        "mean_abs": mean_abs[position],
                        "share": shares[position],
                        "rank": ranks[position],
                    }
                )
        return records

    def _explanation_metric_visualize(self, table: pd.DataFrame, variants: list[str], output_dir: Path) -> None:
        if table.empty:
            return
        table = table[table["subset"] == "all"]
        for key, group in table.groupby("explainer"):
            shares = group.pivot(index="feature", columns="variant", values="share")
            shares = shares[[variant for variant in variants if variant in shares.columns]]
            if CLEAN not in shares.columns:
                continue
            top = shares[CLEAN].nlargest(self.top_k)
            plots.plot_importance(top, str(key), output_dir / f"{key}_global_importance.png")
            if shares.shape[1] > 1:
                in_top = (shares.rank(ascending=False, method="first") <= self.top_k).any(axis=1)
                shares = shares[in_top].sort_values(CLEAN, ascending=False)
                plots.plot_importance_under_attack(shares, str(key), output_dir / f"{key}_importance_under_attack.png")
