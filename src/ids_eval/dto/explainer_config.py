from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ExplainerPluginConfig(BaseModel):
    plugin: str = Field(
        ...,
        description="Plugin name, matched against the class name without underscores and case "
        "(e.g. 'permutation_shap' for class PermutationShap)",
    )
    name: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Name of this entry in file names and metric keys (default: the plugin name). Needed to run "
        "the same plugin more than once, e.g. with different params.",
    )
    params: dict[str, Any] | None = Field(
        default=None,
        description="Optional parameters passed to the explainer's configure() method",
    )

    @property
    def key(self) -> str:
        return self.name or self.plugin


class ExplanationMetricPluginConfig(BaseModel):
    plugin: str = Field(
        ...,
        description="Plugin name, matched against the class name without underscores and case "
        "(e.g. 'rank_correlation' for class RankCorrelation)",
    )
    params: dict[str, Any] | None = Field(
        default=None, description="Optional parameters passed to the metric's prepare() method"
    )


class ExplainerConfig(BaseModel):
    enabled: bool = Field(default=False, description="Whether to run the explainers")
    explainers: list[ExplainerPluginConfig] = Field(
        default_factory=list, description="List of explainer plugins to run"
    )
    metrics: list[ExplanationMetricPluginConfig] = Field(
        default_factory=list,
        description="Explanation metric plugins to run on the stored explanations, in this order. Without any, "
        "the analysis only writes the timings.",
    )
    n_samples: int = Field(
        default=100, gt=0, description="Number of test rows to explain per model and split (balanced across classes)"
    )
    background_size: int = Field(default=100, gt=0, description="Number of training rows used as background data")
    background_source: Literal["benign", "all"] = Field(
        default="benign",
        description="'benign' explains relative to normal traffic, 'all' relative to a random training sample",
    )
    seed: int | None = Field(default=None, description="Seed for row and background sampling (default: general.seed)")
    top_k: int = Field(
        default=10, gt=0, description="Number of most important features shown in the plots of the explanation analysis"
    )
    explain_robustness_sweep: bool = Field(
        default=False,
        description="Also explain the adversarial samples of every epsilon of the robustness sweep. Runs all "
        "explainers once more per epsilon and keeps one copy of the test set per epsilon in memory.",
    )

    @model_validator(mode="after")
    def validate_unique_explainer_keys(self) -> "ExplainerConfig":
        keys = [explainer.key for explainer in self.explainers]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            raise ValueError(
                f"Explainers {duplicates} are configured more than once. Give each entry its own 'name', "
                f"otherwise they would overwrite each other's results."
            )
        return self
