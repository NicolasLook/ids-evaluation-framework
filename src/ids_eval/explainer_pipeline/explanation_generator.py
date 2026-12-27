from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ids_eval.dto.explainer_config import ExplainerConfig, ExplainerPluginConfig
from ids_eval.dto.explanation_context import ExplanationContext, ExplanationRunInfo
from ids_eval.dto.explanation_result import ExplanationResult
from ids_eval.dto.run_config import RunConfig
from ids_eval.enumeration.internal_label import TargetLabel
from ids_eval.explainer_pipeline.explanation_analyzer import ExplanationAnalyzer
from ids_eval.interface.abstract_explainer import (
    AbstractExplainer,
    ExplainerNotApplicableError,
)
from ids_eval.interface.abstract_ids_connector import AbstractIDSConnector
from ids_eval.metrics_pipeline.attack_score import attack_score
from ids_eval.registry.explainer_registry import ExplainerRegistry
from ids_eval.registry.explanation_metric_registry import ExplanationMetricRegistry
from ids_eval.run_config_pipeline.config_manager import ConfigManager


class IdsPredictFn:
    def __init__(self, ids_model: AbstractIDSConnector, feature_names: tuple[str, ...]) -> None:
        self.ids_model = ids_model
        self.feature_names = list(feature_names)
        self.calls = 0
        self.rows = 0
        self.seconds = 0.0

    def __call__(self, data: pd.DataFrame | np.ndarray) -> np.ndarray:
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=self.feature_names)
        start = time.perf_counter()
        _, y_proba = self.ids_model.detect(frame)
        self.seconds += time.perf_counter() - start
        self.calls += 1
        self.rows += len(frame)
        return attack_score(y_proba).reshape(-1, 1)

    def reset_counters(self) -> None:
        self.calls = 0
        self.rows = 0
        self.seconds = 0.0


def _to_json(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


class ExplanationGenerator:
    def __init__(self, config: RunConfig) -> None:
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.settings = (config.evaluation.explainability if config.evaluation else None) or ExplainerConfig()
        self.seed = self.settings.seed if self.settings.seed is not None else config.general.seed
        self.explainers: list[tuple[AbstractExplainer, ExplainerPluginConfig]] = []

        if self.settings.enabled and self.settings.explainers:
            self.explainers = ExplainerRegistry(config).load_plugins(self.settings.explainers)
            for explainer, explainer_cfg in self.explainers:
                explainer.configure(explainer_cfg.params)
            metrics = ExplanationMetricRegistry.from_config(config).load_plugins(
                self.settings.metrics, top_k=self.settings.top_k
            )
            self.analyzer = ExplanationAnalyzer(metrics)

    def is_enabled(self) -> bool:
        return bool(self.explainers)

    def explains_robustness_sweep(self) -> bool:
        return self.is_enabled() and self.settings.explain_robustness_sweep

    def explain(
        self,
        ids_model: AbstractIDSConnector,
        model_plugin: str,
        run_id: str,
        dataset_index: int,
        fold: int | None,
        x_train: pd.DataFrame | None,
        y_train: pd.Series | None,
        x_test: pd.DataFrame,
        y_test: pd.Series,
        adversarial_samples: dict[str, pd.DataFrame] | None = None,
        attack_eps: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if not self.is_enabled():
            return {}
        if self.config.evaluation.general.is_multiclass:
            self.logger.warning("Explainability currently supports binary evaluation only. Skipping.")
            return {}
        if x_train is None or y_train is None:
            self.logger.warning(f"No training data available for run '{run_id}', cannot build background. Skipping.")
            return {}
        if not x_test.index.is_unique:
            self.logger.error(
                f"Test index of run '{run_id}' is not unique, explanations could not be matched. Skipping."
            )
            return {}

        rng = np.random.default_rng(self.seed)
        feature_names = tuple(str(column) for column in x_train.columns)

        x_test = x_test[list(feature_names)]
        x_explain, y_explain = self._select_rows(x_test, y_test, rng)
        background = self._sample_background(x_train, y_train, rng)
        predict_fn = IdsPredictFn(ids_model, feature_names)

        output_dir = ConfigManager.get_report_directory(self.config) / "explanations" / run_id
        context = ExplanationContext(
            predict_fn=predict_fn,
            feature_names=feature_names,
            run=ExplanationRunInfo(
                run_id=run_id,
                model_plugin=model_plugin,
                dataset_index=dataset_index,
                fold=fold,
                attack_name=None,
                output_dir=output_dir,
                seed=self.seed,
            ),
            background=background,
            x_train=x_train,
            y_train=y_train,
            model_handle=ids_model,
        )
        self._explain_variant(context, predict_fn, x_explain, y_explain)

        attack_dirs: list[Path] = []
        used_dirs: set[Path] = set()
        for attack_name, x_adversarial in (adversarial_samples or {}).items():
            if not x_adversarial.index.equals(x_test.index):
                self.logger.warning(
                    f"Samples of attack '{attack_name}' do not have the index of the test data, "
                    f"cannot explain the same rows. Skipping."
                )
                continue
            attack_dir = self._unique_attack_directory(output_dir, attack_name, used_dirs)
            used_dirs.add(attack_dir)
            attack_run = replace(
                context.run,
                attack_name=attack_name,
                attack_eps=(attack_eps or {}).get(attack_name),
                output_dir=attack_dir,
            )
            x_attacked = x_adversarial.loc[x_explain.index, list(feature_names)]
            self._explain_variant(replace(context, run=attack_run), predict_fn, x_attacked, y_explain)
            attack_dirs.append(attack_dir)

        self.logger.info(f"Explanations written to {output_dir}")
        keys = [explainer_cfg.key for _, explainer_cfg in self.explainers]
        return self.analyzer.analyze(output_dir, explainers=keys, attack_directories=attack_dirs)

    def _explain_variant(
        self, context: ExplanationContext, predict_fn: IdsPredictFn, x_explain: pd.DataFrame, y_explain: pd.Series
    ) -> None:
        ids_model = context.model_handle
        run_id, output_dir = context.run.run_id, context.run.output_dir
        variant = f"attack '{context.run.attack_name}'" if context.run.attack_name is not None else "clean data"
        output_dir.mkdir(parents=True, exist_ok=True)

        y_pred, y_proba = ids_model.detect(x_explain)
        predictions = pd.DataFrame(
            {"y_true": y_explain.to_numpy(), "y_pred": np.asarray(y_pred).ravel(), "score": attack_score(y_proba)},
            index=x_explain.index,
        )
        x_explain.to_parquet(output_dir / "rows.parquet")
        predictions.to_parquet(output_dir / "predictions.parquet")

        self.logger.info(
            f"Explaining {len(x_explain)} rows of run '{run_id}' ({variant}) "
            f"with {len(self.explainers)} explainer(s)"
        )
        for explainer, explainer_cfg in self.explainers:
            key = explainer_cfg.key
            predict_fn.reset_counters()
            for stale in output_dir.glob(f"{key}.*"):
                if stale.is_file():
                    stale.unlink()
            try:
                deploy_start = time.perf_counter()
                explainer.deploy(context)
                deploy_seconds = time.perf_counter() - deploy_start
                with self._quiet(ids_model):
                    result = explainer.explain(context, x_explain)
                run_metadata = {
                    "attack_name": context.run.attack_name,
                    "attack_eps": context.run.attack_eps,
                    "deploy_seconds": deploy_seconds,
                    "model_seconds": predict_fn.seconds,
                    "model_calls": predict_fn.calls,
                    "model_rows": predict_fn.rows,
                }
                self._save_result(result, output_dir, key, run_metadata)
                self.logger.info(
                    f"{explainer.name}: {predict_fn.calls} model calls on {predict_fn.rows} rows "
                    f"in {result.metadata.get('runtime_seconds', 0.0):.1f} s"
                )
            except ExplainerNotApplicableError as e:
                self.logger.warning(f"Explainer '{key}' is not applicable to run '{run_id}', skipping: {e}")
            except Exception as e:
                self.logger.error(f"Explainer '{key}' failed for run '{run_id}' ({variant}): {e}")
            finally:
                explainer.release()

    @staticmethod
    def _unique_attack_directory(output_dir: Path, attack_name: str, used_dirs: set[Path]) -> Path:
        slug = re.sub(r"[^a-z0-9]+", "_", attack_name.lower()).strip("_")
        attack_dir = output_dir / f"attack_{slug}"
        suffix = 2
        while attack_dir in used_dirs:
            attack_dir = output_dir / f"attack_{slug}_{suffix}"
            suffix += 1
        return attack_dir

    def _select_rows(
        self, x_test: pd.DataFrame, y_test: pd.Series, rng: np.random.Generator
    ) -> tuple[pd.DataFrame, pd.Series]:
        if self.settings.n_samples > len(x_test):
            self.logger.warning(
                f"n_samples ({self.settings.n_samples}) is larger than the test set, "
                f"explaining all {len(x_test)} test rows instead."
            )
        n_samples = min(self.settings.n_samples, len(x_test))
        labels = y_test.to_numpy()
        classes = np.unique(labels)
        per_class = n_samples // len(classes)

        chosen: list[np.ndarray] = []
        for cls in classes:
            positions = np.where(labels == cls)[0]
            chosen.append(rng.choice(positions, size=min(per_class, len(positions)), replace=False))
        selected = np.concatenate(chosen)

        missing = n_samples - len(selected)
        if missing > 0:
            remaining = np.setdiff1d(np.arange(len(x_test)), selected)
            selected = np.concatenate([selected, rng.choice(remaining, size=missing, replace=False)])

        selected = np.sort(selected)
        return x_test.iloc[selected], y_test.iloc[selected]

    def _sample_background(self, x_train: pd.DataFrame, y_train: pd.Series, rng: np.random.Generator) -> pd.DataFrame:
        pool = x_train
        if self.settings.background_source == "benign":
            benign_mask = (y_train == TargetLabel.BENIGN.value).to_numpy()
            if benign_mask.any():
                pool = x_train[benign_mask]
            else:
                self.logger.warning("No benign rows in the training data, using all rows as background.")
        size = min(self.settings.background_size, len(pool))
        positions = np.sort(rng.choice(len(pool), size=size, replace=False))
        return pool.iloc[positions]

    @staticmethod
    def _save_result(result: ExplanationResult, output_dir: Path, key: str, run_metadata: dict[str, Any]) -> None:
        for name, table in result.tables.items():
            table.to_parquet(output_dir / f"{key}.{name}.parquet")
        metadata = {"explainer": result.explainer, **run_metadata, **result.metadata}
        with open(output_dir / f"{key}.metadata.json", "w") as file:
            json.dump(metadata, file, indent=2, default=_to_json)

    @staticmethod
    @contextmanager
    def _quiet(ids_model: AbstractIDSConnector) -> Generator[None]:
        previous = ids_model.logger.level
        ids_model.logger.setLevel(logging.WARNING)
        try:
            yield
        finally:
            ids_model.logger.setLevel(previous)
