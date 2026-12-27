"""Прогнозы Chronos-Bolt и Chronos-3 по прошлым окнам без обучения."""

from typing import Any

import numpy as np
import pandas as pd

from .data import calculate_test_start

FORECAST_COLUMNS = [
    "ticker",
    "date",
    "forecast_for",
    "horizon_target_date",
    "current_close",
    "forecast_close",
    "expected_return",
]


def load_chronos_pipeline(model_name: str, device: str = "cpu") -> Any:
    """Загрузить Chronos-Bolt или Chronos-3 с Hugging Face для inference."""
    try:
        import torch
        from chronos import BaseChronosPipeline, Chronos3Pipeline
    except ImportError as exc:
        raise ImportError(
            "Для прогнозов установите зависимости: pip install -r requirements.txt"
        ) from exc

    pipeline_class = (
        Chronos3Pipeline if "chronos-3" in model_name.lower() else BaseChronosPipeline
    )
    return pipeline_class.from_pretrained(
        model_name,
        device_map=device,
        dtype=torch.bfloat16,
    )


def _predict_median_at_horizon(
    pipeline: Any, context: np.ndarray, prediction_length: int
) -> float:
    """Получить медиану квантильного прогноза на последнем шаге горизонта."""
    import torch
    from chronos import Chronos3Pipeline

    context_tensor = torch.tensor(context, dtype=torch.float32)
    # Chronos-3 ожидает (n_series, n_variates, history_length), Bolt — 1D ряд.
    if isinstance(pipeline, Chronos3Pipeline):
        context_tensor = context_tensor.reshape(1, 1, -1)

    with torch.inference_mode():
        prediction = pipeline.predict(
            inputs=context_tensor,
            prediction_length=prediction_length,
        )

    # Chronos-3 возвращает список по одному тензору на ряд.
    if isinstance(prediction, list):
        if len(prediction) != 1:
            raise ValueError(f"Ожидался один прогноз, получено: {len(prediction)}")
        prediction = prediction[0]
    if hasattr(prediction, "detach"):
        prediction = prediction.detach().cpu().numpy()
    prediction = np.asarray(prediction)

    if prediction.ndim == 3:
        horizon_quantiles = prediction[0, :, -1]
    elif prediction.ndim == 2:
        horizon_quantiles = prediction[:, -1]
    else:
        raise ValueError(f"Неожиданная форма прогноза модели: {prediction.shape}")
    return float(np.median(horizon_quantiles))


def generate_forecasts(
    prices: pd.DataFrame,
    pipeline: Any,
    context_length: int,
    prediction_length: int,
    test_fraction: float = 0.2,
    stride: int = 1,
    max_forecasts: int | None = None,
) -> pd.DataFrame:
    """Построить walk-forward прогнозы только по прошлым наблюдениям.

    Для целевой даты с индексом ``t`` модель видит значения до ``t - 1``.
    Дата строки результата — день формирования сигнала, поэтому общий backtest
    сможет применить этот сигнал на следующей торговой сессии.
    """
    if prediction_length < 1:
        raise ValueError("prediction_length должен быть положительным")
    if stride < 1:
        raise ValueError("stride должен быть положительным")
    if max_forecasts is not None and max_forecasts < 1:
        raise ValueError("max_forecasts должен быть положительным или null")

    rows: list[dict[str, Any]] = []
    stop = False
    for ticker, group in prices.groupby("ticker", sort=True):
        group = group.sort_values("date").reset_index(drop=True)
        start = calculate_test_start(len(group), test_fraction, context_length)
        values = group["close"].to_numpy(dtype=np.float32)
        dates = pd.to_datetime(group["date"]).reset_index(drop=True)

        for target_index in range(start, len(group), stride):
            context = values[target_index - context_length : target_index]
            current_close = float(values[target_index - 1])
            forecast_close = _predict_median_at_horizon(
                pipeline, context, prediction_length
            )
            horizon_index = target_index + prediction_length - 1
            horizon_date = dates.iloc[horizon_index] if horizon_index < len(group) else pd.NaT
            rows.append(
                {
                    "ticker": str(ticker),
                    "date": dates.iloc[target_index - 1],
                    "forecast_for": dates.iloc[target_index],
                    "horizon_target_date": horizon_date,
                    "current_close": current_close,
                    "forecast_close": forecast_close,
                    "expected_return": forecast_close / current_close - 1.0,
                }
            )
            if max_forecasts is not None and len(rows) >= max_forecasts:
                stop = True
                break
        if stop:
            break

    return pd.DataFrame(rows, columns=FORECAST_COLUMNS)
