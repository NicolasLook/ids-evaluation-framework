from typing import Any

from ids_eval.dto.metric_config import MetricMetadata
from ids_eval.enumeration.explanation import ExplanationTiming
from ids_eval.interface.abstract_static_metric import AbstractStaticMetric


class ExplanationRuntimeMetric(AbstractStaticMetric):
    METRICS = {
        ExplanationTiming.SECONDS_PER_ROW: ("Explanation Time per Row", "s/row", "Time to explain one clean test row"),
        ExplanationTiming.TOTAL_SECONDS: (
            "Explanation Time Total",
            "s",
            "Time to explain the clean rows and all attacked variants",
        ),
    }

    def __init__(self):
        super().__init__()

    def _static_metric_metadata(self, is_multiclass: bool) -> list[MetricMetadata]:
        return [
            MetricMetadata(
                key=self._key(timing, explainer),
                display_name=f"{display_name} ({explainer})",
                category="runtime",
                unit=unit,
                higher_is_better=False,
                description=f"{description} with {explainer}",
                comparison_group=f"explanation_{timing.value}",
                comparison_chart_type="horizontal_bar",
            )
            for explainer in self._explainers()
            for timing, (display_name, unit, description) in self.METRICS.items()
        ]

    def _static_metric_prepare(self) -> None:
        pass

    def _static_metric_calculate(self, metrics: dict[str, Any], is_multiclass: bool) -> dict[str, Any]:
        timings = metrics.get("explanation_timings") or {}
        return {
            self._key(timing, explainer): round(values[timing.value], 6)
            for explainer, values in timings.items()
            for timing in self.METRICS
            if values.get(timing.value) is not None
        }

    def _explainers(self) -> list[str]:
        settings = self.config.evaluation.explainability if self.config.evaluation else None
        if settings is None or not settings.enabled:
            return []
        return [explainer.key for explainer in settings.explainers]

    @staticmethod
    def _key(timing: ExplanationTiming, explainer: str) -> str:
        return f"test_explanation_{timing.value}_{explainer}"
