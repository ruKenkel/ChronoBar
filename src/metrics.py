"""Метрики эффективности и сравнение стратегий."""

import numpy as np
import pandas as pd


def calculate_metrics(
    returns: pd.Series,
    transaction_costs: pd.Series | None = None,
    turnover: pd.Series | None = None,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Рассчитать метрики по чистым периодическим доходностям."""
    returns = pd.to_numeric(returns, errors="coerce").dropna().astype(float)
    if len(returns) < 2:
        raise ValueError("Для расчёта метрик нужно не менее двух доходностей")
    if periods_per_year < 1:
        raise ValueError("periods_per_year должен быть положительным")

    equity = (1.0 + returns).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)
    if equity.iloc[-1] > 0:
        annual_return = float(
            equity.iloc[-1] ** (periods_per_year / len(returns)) - 1.0
        )
    else:
        annual_return = -1.0

    daily_std = float(returns.std(ddof=1))
    annual_volatility = daily_std * np.sqrt(periods_per_year)
    period_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = returns - period_rf
    sharpe = (
        float(excess.mean() / daily_std * np.sqrt(periods_per_year))
        if daily_std > 0
        else float("nan")
    )

    equity_with_start = pd.concat(
        [pd.Series([1.0], dtype=float), equity.reset_index(drop=True)],
        ignore_index=True,
    )
    drawdown = equity_with_start / equity_with_start.cummax() - 1.0

    costs = (
        pd.to_numeric(transaction_costs, errors="coerce").fillna(0.0)
        if transaction_costs is not None
        else pd.Series(0.0, index=returns.index)
    )
    changes = (
        pd.to_numeric(turnover, errors="coerce").fillna(0.0).sum()
        if turnover is not None
        else 0.0
    )
    return {
        "observations": int(len(returns)),
        "total_return": total_return,
        "annualized_return": annual_return,
        "annualized_volatility": float(annual_volatility),
        "sharpe_ratio": sharpe,
        "max_drawdown": float(drawdown.min()),
        "position_changes": float(changes),
        "total_transaction_cost": float(costs.sum()),
    }


def _equal_weight_frame(backtest: pd.DataFrame) -> pd.DataFrame:
    """Усреднить результаты инструментов по датам без взвешивания по капиталу."""
    return backtest.groupby("date").agg(
        net_return=("net_return", "mean"),
        cost=("cost", "mean"),
        turnover=("turnover", "mean"),
    )


def compare_strategies(
    backtests: dict[str, pd.DataFrame],
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """Сравнить равновесные портфели стратегий на одинаковых тестовых данных."""
    rows = []
    for strategy_name, backtest in backtests.items():
        portfolio = _equal_weight_frame(backtest)
        metrics = calculate_metrics(
            portfolio["net_return"],
            transaction_costs=portfolio["cost"],
            turnover=portfolio["turnover"],
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )
        rows.append({"strategy": strategy_name, **metrics})
    return pd.DataFrame(rows)


def equal_weight_returns(backtests: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Собрать доходности стратегий в широкую таблицу для графиков."""
    series = []
    for strategy_name, backtest in backtests.items():
        portfolio = _equal_weight_frame(backtest)["net_return"].rename(strategy_name)
        series.append(portfolio)
    return pd.concat(series, axis=1).sort_index()
