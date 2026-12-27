"""Единая точка входа: TXT → прогнозы моделей → backtest → сравнение."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from src.backtesting import (
    buy_and_hold_signal,
    filter_backtest_to_test,
    run_backtest,
)
from src.data import get_test_start_dates, load_prices_txt
from src.metrics import compare_strategies, equal_weight_returns
from src.strategy import combine_trend_and_forecast, simple_trend_signal
from src.visualization import plot_drawdowns, plot_equity_curves, save_metrics


def parse_args() -> argparse.Namespace:
    """Прочитать аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="Трендовые стратегии с моделями Chronos и локальным TXT-файлом"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.example.json"), help="JSON-конфигурация"
    )
    parser.add_argument("--input", type=Path, help="Переопределить путь к TXT с котировками")
    parser.add_argument(
        "--max-forecasts", type=int, help="Ограничить число прогнозов каждой модели"
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Запустить только buy-and-hold и SMA без загрузки ML-моделей",
    )
    return parser.parse_args()


def _resolve(base_dir: Path, value: str | Path) -> Path:
    """Разрешить относительный путь относительно файла конфигурации."""
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def load_config(path: Path) -> dict[str, Any]:
    """Загрузить JSON-конфигурацию эксперимента."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_model_specs(config: dict[str, Any]) -> list[dict[str, str]]:
    """Вернуть список моделей, сохраняя совместимость с одиночным model_name."""
    if "models" not in config:
        return [{"key": "chronos", "model_name": config["model_name"]}]
    specs = config["models"]
    if not isinstance(specs, list) or not specs:
        raise ValueError("models должен быть непустым списком")

    keys = set()
    for spec in specs:
        key = spec.get("key", "")
        model_name = spec.get("model_name", "")
        if not re.fullmatch(r"[a-z0-9_]+", key):
            raise ValueError(f"Некорректный ключ модели: {key!r}")
        if not model_name:
            raise ValueError(f"Для модели {key!r} не задан model_name")
        if key in keys:
            raise ValueError(f"Повторяющийся ключ модели: {key}")
        keys.add(key)
    return specs


def main() -> None:
    """Выполнить эксперимент и сохранить воспроизводимые выходные файлы."""
    args = parse_args()
    config_path = args.config.resolve()
    base_dir = config_path.parent
    config = load_config(config_path)

    input_path = args.input or _resolve(base_dir, config["input_txt"])
    output_dir = _resolve(base_dir, config.get("output_dir", "results"))
    output_dir.mkdir(parents=True, exist_ok=True)

    prices = load_prices_txt(
        input_path,
        default_ticker=config.get("default_ticker"),
        close_column=config.get("close_column", "close"),
    )
    print(f"Загружено наблюдений: {len(prices)}; инструментов: {prices['ticker'].nunique()}")

    context_length = int(config["context_length"])
    test_fraction = float(config["test_fraction"])
    test_starts = get_test_start_dates(prices, test_fraction, context_length)
    trend = simple_trend_signal(
        prices, int(config["sma_short"]), int(config["sma_long"])
    )
    costs = float(config["transaction_cost_bps"])

    full_backtests = {
        "buy_and_hold": run_backtest(
            prices, buy_and_hold_signal(prices), costs, signal_column="signal"
        ),
        "trend_baseline": run_backtest(
            prices, trend, costs, signal_column="trend_signal"
        ),
    }

    if not args.baseline_only:
        # Тяжёлые библиотеки импортируются только при реальном ML-запуске.
        import pandas as pd
        from time import perf_counter

        from src.forecasting import generate_forecasts, load_chronos_pipeline

        model_specs = get_model_specs(config)
        max_forecasts = (
            args.max_forecasts
            if args.max_forecasts is not None
            else config.get("max_forecasts")
        )
        runtime_rows = []
        for spec in model_specs:
            key = spec["key"]
            model_name = spec["model_name"]

            load_started = perf_counter()
            pipeline = load_chronos_pipeline(model_name, config.get("device", "cpu"))
            load_seconds = perf_counter() - load_started

            forecast_started = perf_counter()
            forecasts = generate_forecasts(
                prices=prices,
                pipeline=pipeline,
                context_length=context_length,
                prediction_length=int(config["prediction_length"]),
                test_fraction=test_fraction,
                stride=int(config.get("forecast_stride", 1)),
                max_forecasts=max_forecasts,
            )
            forecast_seconds = perf_counter() - forecast_started
            del pipeline
            if forecasts.empty:
                raise RuntimeError(f"Модель {model_name} не вернула ни одного прогноза")
            forecasts.insert(0, "model_key", key)
            forecasts.insert(1, "model_name", model_name)
            forecasts.to_csv(output_dir / f"forecasts_{key}.csv", index=False)

            ml_signals = combine_trend_and_forecast(trend, forecasts)
            ml_signals.to_csv(output_dir / f"signals_{key}.csv", index=False)
            strategy_name = f"trend_plus_{key}"
            full_backtests[strategy_name] = run_backtest(
                prices, ml_signals, costs, signal_column="ml_signal"
            )
            runtime_rows.append(
                {
                    "model_key": key,
                    "model_name": model_name,
                    "forecasts": len(forecasts),
                    "load_seconds": load_seconds,
                    "forecast_seconds": forecast_seconds,
                    "total_seconds": load_seconds + forecast_seconds,
                }
            )
            print(
                f"Модель {model_name}: прогнозов {len(forecasts)}, "
                f"inference {forecast_seconds:.2f} с"
            )

            # Старые одиночные конфигурации сохраняют прежние имена файлов.
            if len(model_specs) == 1 and key == "chronos":
                forecasts.to_csv(output_dir / "forecasts.csv", index=False)
                ml_signals.to_csv(output_dir / "signals.csv", index=False)

        pd.DataFrame(runtime_rows).to_csv(output_dir / "model_runtime.csv", index=False)

    test_backtests = {
        name: filter_backtest_to_test(backtest, test_starts)
        for name, backtest in full_backtests.items()
    }
    for name, backtest in test_backtests.items():
        backtest.to_csv(output_dir / f"returns_{name}.csv", index=False)

    metrics = compare_strategies(
        test_backtests,
        periods_per_year=int(config.get("periods_per_year", 252)),
        risk_free_rate=float(config.get("risk_free_rate", 0.0)),
    )
    returns = equal_weight_returns(test_backtests)
    save_metrics(metrics, output_dir / "metrics.csv")
    plot_equity_curves(returns, output_dir / "equity_curves.png")
    plot_drawdowns(returns, output_dir / "drawdowns.png")

    print(metrics.to_string(index=False))
    print(f"Результаты сохранены: {output_dir.resolve()}")
    if args.baseline_only:
        print("Режим baseline-only: ML-модели не загружались и не оценивались.")


if __name__ == "__main__":
    main()
