"""Проверить согласованность результатов CNYRUBF и исполненного notebook."""

import json
from pathlib import Path
import sys

import nbformat as nbf
import numpy as np
import pandas as pd


def main() -> None:
    """Проверить артефакты и вывести метрики качества всех моделей."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from src.data import load_prices_txt

    config = json.loads((root / "config.cnyrubf.json").read_text(encoding="utf-8"))
    results = root / config["output_dir"]
    prices = load_prices_txt(root / config["input_txt"])

    forecast_frames = []
    expected_files = [
        "metrics.csv",
        "model_runtime.csv",
        "equity_curves.png",
        "drawdowns.png",
    ]
    for spec in config["models"]:
        key = spec["key"]
        expected_files.extend(
            [
                f"forecasts_{key}.csv",
                f"signals_{key}.csv",
                f"returns_trend_plus_{key}.csv",
            ]
        )
        frame = pd.read_csv(
            results / f"forecasts_{key}.csv",
            parse_dates=["date", "forecast_for", "horizon_target_date"],
        )
        if frame.empty:
            raise ValueError(f"Пустой файл прогнозов: {key}")
        if not (frame["model_name"] == spec["model_name"]).all():
            raise ValueError(f"Неверное имя модели в прогнозах: {key}")
        if not np.allclose(
            frame["expected_return"],
            frame["forecast_close"] / frame["current_close"] - 1,
        ):
            raise ValueError(f"Некорректная ожидаемая доходность: {key}")
        forecast_frames.append(frame)
    expected_files.extend(["returns_buy_and_hold.csv", "returns_trend_baseline.csv"])

    missing = [name for name in expected_files if not (results / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Отсутствуют результаты: {missing}")
    empty = [name for name in expected_files if (results / name).stat().st_size == 0]
    if empty:
        raise ValueError(f"Пустые выходные файлы: {empty}")

    runtime = pd.read_csv(results / "model_runtime.csv")
    expected_keys = [spec["key"] for spec in config["models"]]
    if runtime["model_key"].tolist() != expected_keys:
        raise ValueError("Таблица времени не соответствует списку моделей")
    if runtime["forecasts"].tolist() != [len(frame) for frame in forecast_frames]:
        raise ValueError("Число прогнозов в таблице времени не совпадает с CSV")
    if (runtime[["load_seconds", "forecast_seconds", "total_seconds"]] < 0).any().any():
        raise ValueError("Отрицательное время выполнения модели")

    forecasts = pd.concat(forecast_frames, ignore_index=True)
    alignment_columns = [
        "ticker",
        "date",
        "forecast_for",
        "horizon_target_date",
        "current_close",
    ]
    grouped = {
        key: group.sort_values("date").reset_index(drop=True)
        for key, group in forecasts.groupby("model_key", sort=False)
    }
    reference_key = config["models"][0]["key"]
    reference = grouped[reference_key]
    for spec in config["models"][1:]:
        pd.testing.assert_frame_equal(
            reference[alignment_columns],
            grouped[spec["key"]][alignment_columns],
            check_dtype=False,
        )

    evaluation = forecasts.dropna(subset=["horizon_target_date"]).merge(
        prices[["ticker", "date", "close"]].rename(
            columns={"date": "horizon_target_date", "close": "actual_close"}
        ),
        on=["ticker", "horizon_target_date"],
        how="left",
        validate="many_to_one",
    )
    if evaluation["actual_close"].isna().any():
        raise ValueError("Для части наступивших горизонтов нет фактической цены")
    evaluation["absolute_error"] = (
        evaluation["forecast_close"] - evaluation["actual_close"]
    ).abs()
    evaluation["squared_error"] = evaluation["absolute_error"] ** 2
    actual_return = evaluation["actual_close"] / evaluation["current_close"] - 1
    evaluation["direction_correct"] = np.sign(evaluation["expected_return"]) == np.sign(
        actual_return
    )

    quality = []
    for spec in config["models"]:
        key = spec["key"]
        rows = evaluation[evaluation["model_key"] == key]
        quality.append(
            {
                "model_key": key,
                "forecasts": len(grouped[key]),
                "evaluated_horizons": len(rows),
                "mae": float(rows["absolute_error"].mean()),
                "rmse": float(np.sqrt(rows["squared_error"].mean())),
                "directional_accuracy": float(rows["direction_correct"].mean()),
            }
        )

    notebook_path = root / "notebooks" / "demo.ipynb"
    notebook = nbf.read(notebook_path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    execution_counts = [cell.execution_count for cell in code_cells]
    if execution_counts != list(range(1, len(code_cells) + 1)):
        raise ValueError(f"Notebook выполнен не последовательно: {execution_counts}")
    errors = [
        output
        for cell in code_cells
        for output in cell.get("outputs", [])
        if output.output_type == "error"
    ]
    if errors:
        raise ValueError(f"В notebook есть ошибки: {len(errors)}")
    image_count = sum(
        "image/png" in output.get("data", {})
        for cell in code_cells
        for output in cell.get("outputs", [])
    )

    print("Проверка выравнивания моделей: OK")
    print(json.dumps({"forecast_quality": quality}, ensure_ascii=False, indent=2))
    print(
        f"Notebook: {len(code_cells)} кодовых ячеек, 0 ошибок, "
        f"{image_count} изображений; все {len(expected_files)} файлов результатов на месте."
    )


if __name__ == "__main__":
    main()
