from __future__ import annotations

import importlib.util
import inspect
import logging
from pathlib import Path

from ids_eval.dto.explainer_config import ExplainerPluginConfig
from ids_eval.dto.run_config import RunConfig
from ids_eval.interface.abstract_explainer import AbstractExplainer

LoadedExplainerPlugins = list[tuple[AbstractExplainer, ExplainerPluginConfig]]


class ExplainerRegistry:
    def __init__(self, config: RunConfig):
        self.logger = logging.getLogger(__name__)
        self.plugin_path = config.general.plugin_explainer_path

    def load_plugins(self, selected: list[ExplainerPluginConfig]) -> LoadedExplainerPlugins:
        available_plugins = self._import_plugins()
        loaded_plugins: LoadedExplainerPlugins = []

        for explainer_cfg in selected:
            plugin_key = explainer_cfg.plugin.lower().replace("_", "")

            try:
                ExplainerClass = available_plugins[plugin_key]
            except KeyError:
                self.logger.error(f"Explainer plugin '{explainer_cfg.plugin}' not found. Skipping.")
                continue

            explainer: AbstractExplainer = ExplainerClass()
            loaded_plugins.append((explainer, explainer_cfg))
            self.logger.info(f"  > Loaded explainer plugin: {explainer_cfg.plugin}")

        return loaded_plugins

    def _import_plugins(self) -> dict[str, type[AbstractExplainer]]:
        plugin_dir = Path(self.plugin_path)

        if not plugin_dir.is_dir():
            self.logger.error(f"Explainer plugin directory not found: {self.plugin_path}")
            raise FileNotFoundError(f"Explainer plugin directory not found: {self.plugin_path}")

        plugins: dict[str, type[AbstractExplainer]] = {}

        for file in plugin_dir.glob("*.py"):
            if file.name.startswith("_"):
                continue

            module_name = file.stem

            try:
                spec = importlib.util.spec_from_file_location(module_name, file)
                if spec is None or spec.loader is None:
                    self.logger.warning(f"Could not load explainer plugin {module_name}")
                    continue

                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

                for name, obj in inspect.getmembers(module, inspect.isclass):
                    if issubclass(obj, AbstractExplainer) and obj is not AbstractExplainer:
                        plugins[name.lower()] = obj
                        self.logger.debug(f"Discovered explainer plugin: {name}")

            except Exception as e:
                self.logger.warning(f"Could not load explainer plugin {module_name}: {e}")

        return plugins
