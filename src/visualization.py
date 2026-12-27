"""Сохранение таблиц и графиков результатов."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curves(returns: pd.DataFrame, output_path: str | Path) -> None:
    """Построить кривые капитала при стартовом значении 1."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    fig, ax = plt.subplots(figsize=(11, 6))
    equity.plot(ax=ax)
    ax.set_title("Стоимость портфеля на тестовом периоде")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Капитал, стартовое значение = 1")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_drawdowns(returns: pd.DataFrame, output_path: str | Path) -> None:
    """Построить просадки от предыдущего максимума капитала."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    drawdowns = equity / equity.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(11, 6))
    drawdowns.plot(ax=ax)
    ax.set_title("Просадки стратегий")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Просадка")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_metrics(metrics: pd.DataFrame, output_path: str | Path) -> None:
    """Сохранить исходные численные значения метрик в CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_path, index=False)
