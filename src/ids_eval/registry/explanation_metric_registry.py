from __future__ import annotations

import importlib.util
import inspect
import logging
from pathlib import Path

from ids_eval.dto.explainer_config import ExplanationMetricPluginConfig
from ids_eval.dto.run_config import RunConfig
from ids_eval.interface.abstract_explanation_metric import AbstractExplanationMetric

DEFAULT_PLUGIN_DIRECTORY = "plugin_explanation_metric"


class ExplanationMetricRegistry:
    def __init__(self, plugin_path: Path | str) -> None:
        self.plugin_path = Path(plugin_path)
        self.logger = logging.getLogger(__name__)

    @classmethod
    def from_config(cls, config: RunConfig) -> ExplanationMetricRegistry:
        path = config.general.plugin_explanation_metric_path
        if path is None:
            return cls(Path(config.general.plugin_explainer_path).parent / DEFAULT_PLUGIN_DIRECTORY)
        return cls(path)

    def load_plugins(
        self, selected: list[ExplanationMetricPluginConfig], top_k: int = 10
    ) -> list[AbstractExplanationMetric]:
        available = self._import_plugins()

        loaded: list[AbstractExplanationMetric] = []
        for plugin_cfg in selected:
            plugin_key = plugin_cfg.plugin.lower().replace("_", "")
            try:
                MetricClass = available[plugin_key]
            except KeyError:
                self.logger.error(f"Explanation metric plugin '{plugin_cfg.plugin}' not found. Skipping.")
                continue
            metric: AbstractExplanationMetric = MetricClass()
            metric.prepare(top_k=top_k, params=plugin_cfg.params)
            loaded.append(metric)
            self.logger.info(f"  > Loaded explanation metric plugin: {plugin_cfg.plugin}")
        return loaded

    def available_plugins(self) -> list[str]:
        return sorted(self._import_plugins())

    def _import_plugins(self) -> dict[str, type[AbstractExplanationMetric]]:
        if not self.plugin_path.is_dir():
            self.logger.error(f"Explanation metric plugin directory not found: {self.plugin_path}")
            raise FileNotFoundError(f"Explanation metric plugin directory not found: {self.plugin_path}")

        plugins: dict[str, type[AbstractExplanationMetric]] = {}
        for file in sorted(self.plugin_path.glob("*.py")):
            if file.name.startswith("_"):
                continue
            module_name = file.stem
            try:
                spec = importlib.util.spec_from_file_location(module_name, file)
                if spec is None or spec.loader is None:
                    self.logger.warning(f"Could not load explanation metric plugin {module_name}")
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

                for name, obj in inspect.getmembers(module, inspect.isclass):
                    if issubclass(obj, AbstractExplanationMetric) and obj is not AbstractExplanationMetric:
                        plugins[name.lower()] = obj
                        self.logger.debug(f"Discovered explanation metric plugin: {name}")
            except Exception as e:
                self.logger.warning(f"Could not load explanation metric plugin {module_name}: {e}")
        return plugins
