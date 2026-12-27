from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_attribution_change_over_eps(changes: pd.DataFrame, panels: dict[str, str], path: Path) -> None:
    if changes.empty or not panels:
        return
    sweep = changes[changes["eps"].notna()]
    if sweep["eps"].nunique() < 2:
        return
    attack = sweep["attack"].iloc[0].split(" eps=")[0]
    _, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5), squeeze=False)
    for axis, (column, title) in zip(axes[0], panels.items()):
        values = sweep.pivot(index="eps", columns="explainer", values=column)
        values.plot(ax=axis, marker="o", grid=True, title=title, xlabel=f"Attack strength ε ({attack})")
        axis.set_ylim(min(0, values.min().min()), max(1, values.max().max()) * 1.05)
    _save(path)


def plot_importance(shares: pd.Series, explainer: str, path: Path) -> None:
    axis = shares.sort_values().plot.barh(figsize=(8, 5), title=f"Global feature importance, clean data ({explainer})")
    axis.bar_label(axis.containers[0], fmt="{:.1%}")
    axis.margins(x=0.12)
    axis.set(xlabel="Share of the total importance", ylabel="")
    _save(path)


def plot_importance_under_attack(shares: pd.DataFrame, explainer: str, path: Path) -> None:
    plt.figure(figsize=(shares.shape[1] + 4, 0.4 * len(shares) + 2.5))
    axis = sns.heatmap(shares, annot=True, fmt=".0%", cmap="Blues", vmin=0, cbar=False)
    axis.set(title=f"Share of the total importance per variant ({explainer})", xlabel="", ylabel="")
    _save(path)


def _save(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
