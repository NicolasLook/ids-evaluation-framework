from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from ids_eval.dto.explainer_config import ExplanationMetricPluginConfig
from ids_eval.dto.explanation_analysis import CLEAN, ExplainedVariant
from ids_eval.enumeration.explanation import ExplanationTiming
from ids_eval.explainer_pipeline.explanation_visualizer import (
    plot_attribution_change_over_eps,
)
from ids_eval.interface.abstract_explanation_metric import AbstractExplanationMetric
from ids_eval.registry.explanation_metric_registry import (
    DEFAULT_PLUGIN_DIRECTORY,
    ExplanationMetricRegistry,
)

ATTACK_DIRECTORY_PREFIX = "attack_"
ATTRIBUTIONS_SUFFIX = ".attributions.parquet"
CLEAN_VS_ATTACKED_TABLE = "clean_vs_attacked"
AGREEMENT_TABLE = "explainer_agreement"
TIMINGS_TABLE = "timings"

Result = TypeVar("Result")


@dataclass(frozen=True)
class _VariantDirectory:
    name: str
    eps: float | None
    directory: Path


class ExplanationAnalyzer:
    ANALYSIS_DIRECTORY = "analysis"

    def __init__(self, metrics: list[AbstractExplanationMetric]) -> None:
        self.logger = logging.getLogger(__name__)
        self.metrics = metrics
        self.panels: dict[str, str] = {}
        for metric in metrics:
            self.panels.update(metric._explanation_metric_pair_panels())
        self._check_names()

    def analyze(
        self,
        run_dir: Path,
        explainers: list[str] | None = None,
        attack_directories: list[Path] | None = None,
    ) -> dict[str, Any]:
        run_dir = Path(run_dir)
        found = sorted(
            path.name.removesuffix(ATTRIBUTIONS_SUFFIX)
            for path in run_dir.glob(f"*{ATTRIBUTIONS_SUFFIX}")
        )
        explainers = (
            found if explainers is None else [key for key in explainers if key in found]
        )
        if not explainers or self._predictions_path(run_dir) is None:
            self.logger.warning(
                f"No attributions found in {run_dir}, nothing to analyze."
            )
            return {}
        directories = self._find_variants(run_dir, attack_directories)

        records: dict[str, list[dict[str, Any]]] = {
            metric.name: [] for metric in self.metrics
        }
        clean_vs_attacked, agreement, timings = [], [], []
        clean: dict[str, ExplainedVariant] = {}
        for directory in directories:
            by_explainer = self._load_variants(directory, explainers)
            identity = {"variant": directory.name, "eps": directory.eps}
            for key, variant in by_explainer.items():
                timings.append(
                    self._run_statistics(key, directory, variant.attributions)
                )
                for metric in self.metrics:
                    for record in self._call(
                        metric, lambda: metric._explanation_metric_variant(variant), []
                    ):
                        records[metric.name].append(
                            {"explainer": key, **identity, **record}
                        )
            if not self.panels:
                continue
            for explained_a, explained_b in combinations(by_explainer.values(), 2):
                if explained_a.attributions.columns.equals(
                    explained_b.attributions.columns
                ):
                    values = self._compare(
                        explained_a.attributions.to_numpy(),
                        explained_b.attributions.to_numpy(),
                    )
                    pair = {
                        "explainer_a": explained_a.explainer,
                        "explainer_b": explained_b.explainer,
                    }
                    agreement.append({**pair, **identity, **values})

            if directory.name == CLEAN:
                clean = by_explainer
                continue
            for key, variant in by_explainer.items():
                clean_vs_attacked += self._compare_with_clean(clean.get(key), variant)

        tables = {name: pd.DataFrame(rows) for name, rows in records.items()}
        tables[CLEAN_VS_ATTACKED_TABLE] = pd.DataFrame(clean_vs_attacked)
        tables[AGREEMENT_TABLE] = pd.DataFrame(agreement)
        tables[TIMINGS_TABLE] = pd.DataFrame(timings)
        output_dir = run_dir / self.ANALYSIS_DIRECTORY
        self._write(tables, output_dir)
        self._visualize(
            tables, [directory.name for directory in directories], output_dir / "plots"
        )
        self.logger.info(f"Explanation analysis written to {output_dir}")
        return self._reported_timings(tables[TIMINGS_TABLE])

    def _check_names(self) -> None:
        names = [metric.name for metric in self.metrics]
        reserved = {CLEAN_VS_ATTACKED_TABLE, AGREEMENT_TABLE, TIMINGS_TABLE}
        clashes = sorted(
            {name for name in names if names.count(name) > 1 or name in reserved}
        )
        if clashes:
            raise ValueError(
                f"Explanation metric names {clashes} are used more than once or reserved ({sorted(reserved)})."
            )

    def _call(
        self,
        metric: AbstractExplanationMetric,
        hook: Callable[[], Result],
        default: Result,
    ) -> Result:
        try:
            return hook()
        except Exception as e:
            self.logger.error(
                f"Explanation metric '{metric.name}' failed, continuing without it: {e}"
            )
            self.logger.exception(e)
            return default

    def _find_variants(
        self, run_dir: Path, attack_directories: list[Path] | None
    ) -> list[_VariantDirectory]:
        if attack_directories is None:
            attack_directories = sorted(run_dir.glob(f"{ATTACK_DIRECTORY_PREFIX}*"))
        attacks = []
        for directory in attack_directories:
            if self._predictions_path(directory) is None:
                continue
            name, eps = directory.name.removeprefix(ATTACK_DIRECTORY_PREFIX), None
            for metadata_path in sorted(directory.glob("*.metadata.json")):
                metadata = self._read_metadata(metadata_path)
                name = metadata.get("attack_name") or name
                eps = metadata.get("attack_eps")
                break
            attacks.append(_VariantDirectory(name=name, eps=eps, directory=directory))
        attacks.sort(key=lambda variant: (variant.eps is not None, variant.eps or 0.0))
        return [_VariantDirectory(name=CLEAN, eps=None, directory=run_dir), *attacks]

    def _load_variants(
        self, directory: _VariantDirectory, explainers: list[str]
    ) -> dict[str, ExplainedVariant]:
        rows = pd.read_parquet(
            self._predictions_path(directory.directory), columns=["y_true", "y_pred"]
        )
        by_explainer = {}
        for key in explainers:
            attributions = self._load_attributions(directory.directory, key, rows.index)
            if attributions is not None:
                by_explainer[key] = ExplainedVariant(
                    name=directory.name,
                    eps=directory.eps,
                    explainer=key,
                    attributions=attributions,
                    rows=rows,
                )
        return by_explainer

    def _load_attributions(
        self, directory: Path, key: str, row_index: pd.Index
    ) -> pd.DataFrame | None:
        path = directory / f"{key}{ATTRIBUTIONS_SUFFIX}"
        if not path.exists():
            return None
        table = pd.read_parquet(path)
        if not table.empty and isinstance(table.index, pd.MultiIndex):
            table = table.xs(table.index.get_level_values(-1)[0], level=-1)
        elif not table.empty and {"output", "base_value"} <= set(table.columns):
            table = table[table["output"] == table["output"].iloc[0]].drop(
                columns=["output", "base_value"]
            )
        else:
            self.logger.warning(
                f"{path} does not have the layout of attribution_tables(), skipping it."
            )
            return None
        if not table.index.equals(row_index):
            self.logger.warning(
                f"{path} does not have one line per explained row, skipping it."
            )
            return None
        return table

    @staticmethod
    def _predictions_path(directory: Path) -> Path | None:
        for name in ("predictions.parquet", "rows.parquet"):
            if (directory / name).exists():
                return directory / name
        return None

    @staticmethod
    def _read_metadata(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with open(path) as file:
            return json.load(file)

    def _compare(self, values_a: np.ndarray, values_b: np.ndarray) -> dict[str, Any]:
        comparison: dict[str, Any] = {"n_rows": len(values_a)}
        for metric in self.metrics:
            comparison.update(
                self._call(
                    metric,
                    lambda: metric._explanation_metric_pair(values_a, values_b),
                    {},
                )
            )
        return comparison

    def _compare_with_clean(
        self, clean: ExplainedVariant | None, attacked: ExplainedVariant
    ) -> list[dict[str, Any]]:
        if clean is None or not attacked.attributions.columns.equals(
            clean.attributions.columns
        ):
            return []
        if not attacked.rows.index.equals(clean.rows.index):
            self.logger.warning(
                f"Variant '{attacked.name}' does not explain the clean rows, not compared with them."
            )
            return []
        values = self._compare(
            clean.attributions.to_numpy(), attacked.attributions.to_numpy()
        )
        return [
            {
                "explainer": attacked.explainer,
                "attack": attacked.name,
                "eps": attacked.eps,
                **values,
            }
        ]

    def _run_statistics(
        self, key: str, directory: _VariantDirectory, table: pd.DataFrame
    ) -> dict[str, Any]:
        metadata = self._read_metadata(directory.directory / f"{key}.metadata.json")
        deploy_seconds = metadata.get("deploy_seconds")
        explain_seconds = metadata.get("runtime_seconds")
        total = (
            (deploy_seconds or 0.0) + explain_seconds
            if explain_seconds is not None
            else None
        )
        return {
            "explainer": key,
            "variant": directory.name,
            "eps": directory.eps,
            "n_rows": len(table),
            "n_features": table.shape[1],
            "background_size": metadata.get("background_size"),
            "deploy_seconds": deploy_seconds,
            "explain_seconds": explain_seconds,
            "model_seconds": metadata.get("model_seconds"),
            "model_calls": metadata.get("model_calls"),
            "model_rows": metadata.get("model_rows"),
            ExplanationTiming.TOTAL_SECONDS.value: total,
            ExplanationTiming.SECONDS_PER_ROW.value: total / len(table)
            if total is not None and len(table)
            else None,
        }

    @staticmethod
    def _write(tables: dict[str, pd.DataFrame], output_dir: Path) -> None:
        output_dir.mkdir(exist_ok=True)
        for stale in output_dir.glob("*.parquet"):
            stale.unlink()
        for name, table in tables.items():
            if not table.empty:
                table.to_parquet(output_dir / f"{name}.parquet", index=False)

    def _visualize(
        self, tables: dict[str, pd.DataFrame], variants: list[str], plots_dir: Path
    ) -> None:
        plots_dir.mkdir(exist_ok=True)
        for stale in plots_dir.glob("*.png"):
            stale.unlink()
        for metric in self.metrics:
            table = tables[metric.name]
            self._call(
                metric,
                lambda: metric._explanation_metric_visualize(
                    table, variants, plots_dir
                ),
                None,
            )
        try:
            path = plots_dir / "attribution_change_over_eps.png"
            plot_attribution_change_over_eps(
                tables[CLEAN_VS_ATTACKED_TABLE], self.panels, path
            )
        except Exception as e:
            self.logger.error(
                f"Plotting the attribution change over the attack strength failed: {e}"
            )
            self.logger.exception(e)

    @staticmethod
    def _reported_timings(timings: pd.DataFrame) -> dict[str, Any]:
        def number(value: Any) -> float | None:
            return None if value is None or pd.isna(value) else float(value)

        if timings.empty:
            return {}
        per_row, total = (
            ExplanationTiming.SECONDS_PER_ROW.value,
            ExplanationTiming.TOTAL_SECONDS.value,
        )
        reported: dict[str, Any] = {}
        for key, group in timings.groupby("explainer"):
            clean = group[group["variant"] == CLEAN]
            reported[str(key)] = {
                per_row: number(clean[per_row].iloc[0]) if len(clean) else None,
                total: number(group[total].sum(min_count=1)),
            }
        return reported


# todo: remove in final version
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) < 2:
        sys.exit(
            "Usage: python -m ids_eval.explainer_pipeline.explanation_analyzer <report>/explanations/<run_id> "
            f"[<plugin folder, default {DEFAULT_PLUGIN_DIRECTORY}/> [<metric> ...]]\n"
            "Without metric names every plugin of the folder runs, since there is no run config to list them."
        )
    registry = ExplanationMetricRegistry(
        sys.argv[2] if len(sys.argv) > 2 else DEFAULT_PLUGIN_DIRECTORY
    )
    names = sys.argv[3:] or registry.available_plugins()
    plugins = registry.load_plugins(
        [ExplanationMetricPluginConfig(plugin=name) for name in names]
    )
    print(json.dumps(ExplanationAnalyzer(plugins).analyze(Path(sys.argv[1])), indent=2))
