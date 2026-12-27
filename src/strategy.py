"""Формирование классических трендовых и ML-фильтрованных сигналов."""

import pandas as pd


def simple_trend_signal(
    prices: pd.DataFrame, short_window: int, long_window: int
) -> pd.DataFrame:
    """Вернуть ``1`` при быстрой SMA выше медленной, иначе ``0``."""
    if short_window < 1 or long_window < 2:
        raise ValueError("Некорректные окна скользящих средних")
    if short_window >= long_window:
        raise ValueError("short_window должен быть меньше long_window")

    result = prices.sort_values(["ticker", "date"]).copy()
    grouped = result.groupby("ticker", group_keys=False)["close"]
    result["sma_short"] = grouped.transform(
        lambda series: series.rolling(short_window, min_periods=short_window).mean()
    )
    result["sma_long"] = grouped.transform(
        lambda series: series.rolling(long_window, min_periods=long_window).mean()
    )
    result["trend_signal"] = (
        (result["sma_short"] > result["sma_long"]) & result["sma_long"].notna()
    ).astype(int)
    return result[["ticker", "date", "sma_short", "sma_long", "trend_signal"]]


def combine_trend_and_forecast(
    trend_signal: pd.DataFrame, forecasts: pd.DataFrame
) -> pd.DataFrame:
    """Оставить позицию только при тренде и положительном прогнозе.

    Между датами прогнозирования последнее ML-подтверждение сохраняется.
    До первого прогноза ML-сигнал равен нулю.
    """
    required = {"ticker", "date", "expected_return"}
    missing = required.difference(forecasts.columns)
    if missing:
        raise ValueError(f"В прогнозах нет колонок: {sorted(missing)}")
    if forecasts.duplicated(["ticker", "date"]).any():
        raise ValueError("Прогнозы содержат повторы ticker + date")

    result = trend_signal.merge(
        forecasts[["ticker", "date", "expected_return"]],
        on=["ticker", "date"],
        how="left",
        validate="one_to_one",
    ).sort_values(["ticker", "date"])
    result["expected_return"] = result.groupby("ticker")["expected_return"].ffill()
    result["ml_signal"] = (
        (result["trend_signal"] == 1) & (result["expected_return"] > 0)
    ).astype(int)
    return result[["ticker", "date", "trend_signal", "ml_signal", "expected_return"]]
