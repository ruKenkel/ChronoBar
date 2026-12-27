"""Историческое тестирование long/flat-стратегий без look-ahead bias."""

import pandas as pd


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    transaction_cost_bps: float,
    signal_column: str = "signal",
) -> pd.DataFrame:
    """Применить сигнал на следующий день и рассчитать доходность после издержек."""
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps не может быть отрицательным")
    if signal_column not in signals.columns:
        raise ValueError(f"В сигналах нет колонки '{signal_column}'")

    result = prices.merge(
        signals[["ticker", "date", signal_column]],
        on=["ticker", "date"],
        how="left",
        validate="one_to_one",
    ).sort_values(["ticker", "date"])
    result[signal_column] = result[signal_column].fillna(0).astype(int)
    if not result[signal_column].isin([0, 1]).all():
        raise ValueError("Базовый backtest поддерживает только сигналы 0 и 1")

    grouped = result.groupby("ticker", group_keys=False)
    result["asset_return"] = grouped["close"].pct_change().fillna(0.0)
    # Сигнал после закрытия t действует на доходность следующей сессии t + 1.
    result["position"] = grouped[signal_column].shift(1).fillna(0).astype(int)
    result["turnover"] = (
        result["position"] - grouped["position"].shift(1).fillna(0)
    ).abs()
    result["cost"] = result["turnover"] * transaction_cost_bps / 10_000.0
    result["gross_return"] = result["position"] * result["asset_return"]
    result["net_return"] = result["gross_return"] - result["cost"]
    return result[
        [
            "ticker",
            "date",
            "close",
            "position",
            "asset_return",
            "gross_return",
            "turnover",
            "cost",
            "net_return",
        ]
    ]


def buy_and_hold_signal(prices: pd.DataFrame) -> pd.DataFrame:
    """Создать сигнал постоянного удержания актива."""
    result = prices[["ticker", "date"]].copy()
    result["signal"] = 1
    return result


def filter_backtest_to_test(
    backtest: pd.DataFrame, test_start_dates: dict[str, pd.Timestamp]
) -> pd.DataFrame:
    """Оставить только заранее определённые тестовые даты каждого инструмента."""
    starts = backtest["ticker"].map(test_start_dates)
    if starts.isna().any():
        raise ValueError("Для части инструментов не определена дата начала теста")
    result = backtest[backtest["date"] >= starts].copy()
    if result.empty:
        raise ValueError("Тестовый период не содержит наблюдений")
    return result.reset_index(drop=True)
