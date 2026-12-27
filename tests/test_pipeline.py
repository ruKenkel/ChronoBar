"""Автоматические проверки ключевых инвариантов прототипа."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.backtesting import run_backtest
from src.data import load_prices_txt
from main import get_model_specs
from src.forecasting import generate_forecasts
from src.strategy import simple_trend_signal


class DataLoaderTests(unittest.TestCase):
    def test_finam_style_columns_and_decimal_comma(self) -> None:
        content = (
            "<DATE>\t<TICKER>\t<CLOSE>\n"
            "20240102\tTEST\t100,5\n"
            "20240103\tTEST\t101,25\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quotes.txt"
            path.write_text(content, encoding="utf-8")
            result = load_prices_txt(path)
        self.assertEqual(result["ticker"].tolist(), ["TEST", "TEST"])
        self.assertEqual(result["close"].tolist(), [100.5, 101.25])
        self.assertEqual(result.iloc[0]["date"], pd.Timestamp("2024-01-02"))

    def test_default_ticker_and_semicolon(self) -> None:
        content = "date;close\n2024-01-02;100,5\n2024-01-03;101,25\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quotes.txt"
            path.write_text(content, encoding="utf-8")
            result = load_prices_txt(path, default_ticker="LOCAL")
        self.assertEqual(result["ticker"].unique().tolist(), ["LOCAL"])

    def test_duplicate_observations_are_rejected(self) -> None:
        content = "date,ticker,close\n2024-01-02,A,100\n2024-01-02,A,101\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quotes.txt"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "повторы"):
                load_prices_txt(path)


class StrategyTests(unittest.TestCase):
    @staticmethod
    def prices(closes: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": pd.bdate_range("2024-01-01", periods=len(closes)),
                "ticker": "TEST",
                "close": closes,
            }
        )

    def test_backtest_applies_signal_on_next_session(self) -> None:
        prices = self.prices([100.0, 110.0, 99.0, 99.0])
        signals = prices[["ticker", "date"]].copy()
        signals["signal"] = [1, 0, 0, 0]
        result = run_backtest(prices, signals, transaction_cost_bps=0)
        self.assertEqual(result["position"].tolist(), [0, 1, 0, 0])
        np.testing.assert_allclose(result["net_return"], [0.0, 0.1, 0.0, 0.0])

    def test_trend_signal_uses_only_available_history(self) -> None:
        result = simple_trend_signal(self.prices([1, 2, 3, 4, 5]), 2, 3)
        self.assertEqual(result["trend_signal"].tolist(), [0, 0, 1, 1, 1])


class FakePipeline:
    """Имитация quantile-прогноза для проверки границ входных окон."""

    def __init__(self) -> None:
        self.contexts: list[np.ndarray] = []

    def predict(self, inputs: torch.Tensor, prediction_length: int) -> torch.Tensor:
        context = inputs
        self.contexts.append(context.numpy().copy())
        last = context[-1]
        quantiles = torch.stack([last * 0.9, last, last * 1.1])
        return quantiles.reshape(1, 3, 1).repeat(1, 1, prediction_length)


class FakeListPipeline(FakePipeline):
    """Имитация формата Chronos-3: список с одним тензором на ряд."""

    def predict(
        self, inputs: torch.Tensor, prediction_length: int
    ) -> list[torch.Tensor]:
        return [super().predict(inputs, prediction_length)]


class ForecastAlignmentTests(unittest.TestCase):
    def test_model_never_receives_target_or_future_values(self) -> None:
        prices = StrategyTests.prices(list(range(100, 112)))
        pipeline = FakePipeline()
        forecasts = generate_forecasts(
            prices,
            pipeline,
            context_length=4,
            prediction_length=2,
            test_fraction=0.25,
            stride=1,
        )
        self.assertEqual(len(forecasts), 3)
        np.testing.assert_array_equal(
            pipeline.contexts[0], np.array([105, 106, 107, 108], dtype=np.float32)
        )
        self.assertEqual(forecasts.iloc[0]["date"], prices.iloc[8]["date"])
        self.assertEqual(forecasts.iloc[0]["forecast_for"], prices.iloc[9]["date"])
        self.assertNotIn(109, pipeline.contexts[0])

    def test_chronos3_list_prediction_is_unwrapped(self) -> None:
        prices = StrategyTests.prices(list(range(100, 112)))
        pipeline = FakeListPipeline()
        forecasts = generate_forecasts(
            prices,
            pipeline,
            context_length=4,
            prediction_length=2,
            test_fraction=0.25,
            stride=1,
            max_forecasts=1,
        )
        self.assertEqual(len(forecasts), 1)
        self.assertAlmostEqual(forecasts.iloc[0]["forecast_close"], 108.0)
        self.assertAlmostEqual(forecasts.iloc[0]["expected_return"], 0.0)


class ModelConfigurationTests(unittest.TestCase):
    def test_two_models_keep_stable_keys_and_order(self) -> None:
        specs = get_model_specs(
            {
                "models": [
                    {"key": "bolt", "model_name": "amazon/chronos-bolt-tiny"},
                    {"key": "chronos3", "model_name": "amazon/chronos-3-tiny"},
                ]
            }
        )
        self.assertEqual([spec["key"] for spec in specs], ["bolt", "chronos3"])
        self.assertEqual(specs[1]["model_name"], "amazon/chronos-3-tiny")

    def test_duplicate_model_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Повторяющийся ключ"):
            get_model_specs(
                {
                    "models": [
                        {"key": "same", "model_name": "model-a"},
                        {"key": "same", "model_name": "model-b"},
                    ]
                }
            )

    def test_legacy_single_model_config_is_supported(self) -> None:
        specs = get_model_specs({"model_name": "amazon/chronos-bolt-tiny"})
        self.assertEqual(
            specs, [{"key": "chronos", "model_name": "amazon/chronos-bolt-tiny"}]
        )


if __name__ == "__main__":
    unittest.main()
