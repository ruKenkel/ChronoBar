"""Собрать демонстрационный notebook по сравнению моделей на CNYRUBF."""

from pathlib import Path

import nbformat as nbf


def code(source: str):
    """Создать кодовую ячейку без начальных пустых строк."""
    return nbf.v4.new_code_cell(source.strip())


def markdown(source: str):
    """Создать Markdown-ячейку без начальных пустых строк."""
    return nbf.v4.new_markdown_cell(source.strip())


def main() -> None:
    """Записать notebook с воспроизводимой последовательностью анализа."""
    root = Path(__file__).resolve().parents[1]
    notebook = nbf.v4.new_notebook()
    notebook.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        }
    )

    cells = [
        markdown(
            """
# CNYRUBF: трендовая стратегия с Chronos-Bolt и Chronos-3

**Цель демонстрации:** сравнить три предобученные модели временных рядов на одном
и том же пути от локальных TXT-котировок до прогноза, торгового сигнала и backtest.

Меняется только модель. Входные окна, даты прогнозов, горизонт, правила стратегии
и издержки одинаковы. Используются реальные дневные данные Московской биржи. В поле
`close` сохранена расчётная цена фьючерса `SETTLEPRICE`. Результаты не являются
инвестиционной рекомендацией.
            """
        ),
        markdown("## 1. Импорты и пути к файлам"),
        code(
            """
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

%matplotlib inline
warnings.filterwarnings("ignore", message="IProgress not found.*")
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda value: f"{value:,.4f}")

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = PROJECT_ROOT / "data" / "CNYRUBF.txt"
RESULTS_PATH = PROJECT_ROOT / "results" / "cnyrubf"
MODELS = {
    "chronos_bolt_tiny": {
        "label": "Chronos-Bolt Tiny",
        "model_name": "amazon/chronos-bolt-tiny",
    },
    "chronos_3_tiny": {
        "label": "Chronos-3 Tiny",
        "model_name": "amazon/chronos-3-tiny",
    },
    "chronos_3_small": {
        "label": "Chronos-3 Small",
        "model_name": "amazon/chronos-3-small",
    },
}
print(f"Корень проекта: {PROJECT_ROOT}")
            """
        ),
        markdown("## 2. Загрузка и проверка TXT"),
        code(
            """
from src.data import load_prices_txt

prices = load_prices_txt(DATA_PATH)
summary = pd.DataFrame(
    {
        "Показатель": ["Наблюдений", "Инструментов", "Первая дата", "Последняя дата", "Пропуски", "Дубликаты"],
        "Значение": [
            len(prices),
            prices["ticker"].nunique(),
            prices["date"].min().date(),
            prices["date"].max().date(),
            int(prices.isna().sum().sum()),
            int(prices.duplicated(["ticker", "date"]).sum()),
        ],
    }
)
display(summary)
display(prices.head())
display(prices.tail())
            """
        ),
        markdown(
            """
## 3. Визуальный обзор временного ряда

Ряд содержит торговые, а не календарные дни. Большие промежутки между соседними
точками на оси могут соответствовать выходным и праздникам.
            """
        ),
        code(
            """
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(prices["date"], prices["close"], linewidth=1.2)
ax.set_title("CNYRUBF: дневная расчётная цена")
ax.set_xlabel("Дата")
ax.set_ylabel("Рубли за 1 CNY")
ax.grid(alpha=0.25)
plt.show()
            """
        ),
        markdown("## 4. Граница итогового тестового периода"),
        code(
            """
from src.data import get_test_start_dates

CONTEXT_LENGTH = 64
TEST_FRACTION = 0.2
PREDICTION_LENGTH = 5
FORECAST_STRIDE = 5

test_starts = get_test_start_dates(prices, TEST_FRACTION, CONTEXT_LENGTH)
for ticker, start_date in test_starts.items():
    test_rows = prices[(prices["ticker"] == ticker) & (prices["date"] >= start_date)]
    print(f"{ticker}: тест с {start_date.date()} по {test_rows['date'].max().date()}; наблюдений: {len(test_rows)}")
            """
        ),
        markdown(
            """
## 5. Один реальный прогноз каждой модели

Обе модели используются без обучения. Для первой тестовой даты каждая получает
только одни и те же 64 предыдущие расчётные цены. Медиана квантильного прогноза
сравнивается с последней известной ценой и преобразуется в ожидаемую доходность.

Первый запуск может потребовать загрузку весов с Hugging Face.
            """
        ),
        code(
            """
from src.forecasting import generate_forecasts, load_chronos_pipeline

one_forecast_frames = []
for model_key, model_info in MODELS.items():
    pipeline = load_chronos_pipeline(model_info["model_name"], device="cpu")
    one_model_forecast = generate_forecasts(
        prices=prices,
        pipeline=pipeline,
        context_length=CONTEXT_LENGTH,
        prediction_length=PREDICTION_LENGTH,
        test_fraction=TEST_FRACTION,
        stride=FORECAST_STRIDE,
        max_forecasts=1,
    )
    del pipeline
    one_model_forecast.insert(0, "model_key", model_key)
    one_model_forecast.insert(1, "model_name", model_info["model_name"])
    one_forecast_frames.append(one_model_forecast)

one_forecasts = pd.concat(one_forecast_frames, ignore_index=True)
alignment_columns = ["ticker", "date", "forecast_for", "horizon_target_date", "current_close"]
if len(one_forecasts[alignment_columns].drop_duplicates()) != 1:
    raise ValueError("Модели получили разные входные окна или даты прогноза")

display(one_forecasts.T)
row = one_forecasts.iloc[0]
print(f"Сигнал сформирован после: {row['date'].date()}")
print(f"Ближайшая дата применения: {row['forecast_for'].date()}")
print(f"Горизонт прогноза: {row['horizon_target_date'].date()}")
for _, model_row in one_forecasts.iterrows():
    label = MODELS[model_row["model_key"]]["label"]
    print(f"{label}: ожидаемая доходность к горизонту {model_row['expected_return']:.2%}")
            """
        ),
        markdown(
            """
### Входное окно и результат одного прогноза

Точка прогноза относится к `horizon_target_date`, а не к ближайшей дате применения
сигнала. Это важно для корректного сравнения с фактической ценой.
            """
        ),
        code(
            """
ticker_rows = prices[prices["ticker"] == row["ticker"]].sort_values("date").reset_index(drop=True)
origin_index = ticker_rows.index[ticker_rows["date"] == row["date"]][0]
context = ticker_rows.iloc[origin_index - CONTEXT_LENGTH + 1 : origin_index + 1]
actual_at_horizon = ticker_rows.loc[ticker_rows["date"] == row["horizon_target_date"], "close"].iloc[0]

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(context["date"], context["close"], label="Общее прошлое окно", linewidth=1.5)
for _, model_row in one_forecasts.iterrows():
    label = MODELS[model_row["model_key"]]["label"]
    ax.plot(
        [model_row["date"], model_row["horizon_target_date"]],
        [model_row["current_close"], model_row["forecast_close"]],
        marker="o",
        linestyle="--",
        label=label,
    )
ax.scatter(row["horizon_target_date"], actual_at_horizon, color="black", zorder=5, label="Факт на горизонте")
ax.set_title("Один прогноз каждой модели на общем входном окне")
ax.set_xlabel("Дата")
ax.set_ylabel("Цена")
ax.legend()
ax.grid(alpha=0.25)
plt.show()
            """
        ),
        markdown(
            """
## 6. Полный сохранённый эксперимент

Ниже используются результаты заранее выполненной команды:

```bash
python main.py --config config.cnyrubf.json
```

В эксперименте нет ограничения `max_forecasts`: получено по 48 прогнозов на модель
с шагом пять торговых дней. Повторный расчёт всех прогнозов в notebook не требуется.
            """
        ),
        code(
            """
required_files = ["metrics.csv", "equity_curves.png", "drawdowns.png"]
for model_key in MODELS:
    required_files.extend([f"forecasts_{model_key}.csv", f"signals_{model_key}.csv"])
missing = [name for name in required_files if not (RESULTS_PATH / name).exists()]
if missing:
    raise FileNotFoundError(
        f"Нет сохранённых результатов: {missing}. Сначала выполните python main.py --config config.cnyrubf.json"
    )

forecast_frames = []
signal_frames = []
for model_key, model_info in MODELS.items():
    model_forecasts = pd.read_csv(
        RESULTS_PATH / f"forecasts_{model_key}.csv",
        parse_dates=["date", "forecast_for", "horizon_target_date"],
    )
    model_signals = pd.read_csv(
        RESULTS_PATH / f"signals_{model_key}.csv", parse_dates=["date"]
    )
    model_forecasts["model_label"] = model_info["label"]
    model_signals["model_key"] = model_key
    forecast_frames.append(model_forecasts)
    signal_frames.append(model_signals)

forecasts = pd.concat(forecast_frames, ignore_index=True)
signals = pd.concat(signal_frames, ignore_index=True)
metrics = pd.read_csv(RESULTS_PATH / "metrics.csv")
model_runtime = pd.read_csv(RESULTS_PATH / "model_runtime.csv")
model_runtime["model_label"] = model_runtime["model_key"].map(
    lambda key: MODELS[key]["label"]
)

# Проверяем, что сравнение моделей действительно проведено на одинаковых окнах.
grouped_forecasts = {
    key: group.sort_values("date").reset_index(drop=True)
    for key, group in forecasts.groupby("model_key", sort=False)
}
reference_key = next(iter(MODELS))
reference = grouped_forecasts[reference_key]
for model_key in list(MODELS)[1:]:
    pd.testing.assert_frame_equal(
        reference[alignment_columns],
        grouped_forecasts[model_key][alignment_columns],
        check_dtype=False,
    )

counts = forecasts.groupby("model_label", sort=False).size().rename("Прогнозов").to_frame()
display(counts)
runtime_display = model_runtime[
    ["model_label", "forecasts", "load_seconds", "forecast_seconds", "total_seconds"]
].rename(
    columns={
        "model_label": "Модель",
        "forecasts": "Прогнозов",
        "load_seconds": "Загрузка, с",
        "forecast_seconds": "48 прогнозов, с",
        "total_seconds": "Всего, с",
    }
)
display(runtime_display)
print("Время загрузки может включать скачивание; скорость моделей сравниваем по inference.")
print(f"Всего загружено прогнозов: {len(forecasts)}; даты и входные цены совпадают.")
display(forecasts.head())
display(signals.groupby("model_key", sort=False).tail(3))
            """
        ),
        markdown(
            """
## 7. Качество прогнозов на наступивших горизонтах

Сравнение выполняется по `horizon_target_date`. Последние прогнозы, горизонт
которых выходит за доступную историю, из численной оценки исключаются. Метрики
рассчитываются отдельно для каждой модели на одних и тех же датах.
            """
        ),
        code(
            """
evaluation = forecasts.dropna(subset=["horizon_target_date"]).merge(
    prices[["ticker", "date", "close"]].rename(
        columns={"date": "horizon_target_date", "close": "actual_close"}
    ),
    on=["ticker", "horizon_target_date"],
    how="left",
    validate="many_to_one",
)
if evaluation["actual_close"].isna().any():
    raise ValueError("Для части горизонтов отсутствует фактическая цена")

evaluation["actual_return"] = evaluation["actual_close"] / evaluation["current_close"] - 1
evaluation["absolute_error"] = (evaluation["forecast_close"] - evaluation["actual_close"]).abs()
evaluation["squared_error"] = (evaluation["forecast_close"] - evaluation["actual_close"]) ** 2
evaluation["direction_correct"] = np.sign(evaluation["expected_return"]) == np.sign(evaluation["actual_return"])

forecast_quality = (
    evaluation.groupby(["model_key", "model_label"], sort=False)
    .agg(
        evaluated_horizons=("actual_close", "size"),
        mae=("absolute_error", "mean"),
        rmse=("squared_error", lambda values: np.sqrt(values.mean())),
        directional_accuracy=("direction_correct", "mean"),
    )
    .reset_index()
)
formatted_quality = forecast_quality.rename(
    columns={
        "model_label": "Модель",
        "evaluated_horizons": "Оценено горизонтов",
        "mae": "MAE",
        "rmse": "RMSE",
        "directional_accuracy": "Точность направления",
    }
)[["Модель", "Оценено горизонтов", "MAE", "RMSE", "Точность направления"]].copy()
formatted_quality["Точность направления"] = formatted_quality["Точность направления"].map(lambda value: f"{value:.2%}")
display(formatted_quality)
for _, quality_row in forecast_quality.iterrows():
    print(
        f"{quality_row['model_label']}: MAE {quality_row['mae']:.4f}, "
        f"RMSE {quality_row['rmse']:.4f}, направление {quality_row['directional_accuracy']:.2%}."
    )
            """
        ),
        code(
            """
actual_data = evaluation.drop_duplicates("horizon_target_date").sort_values("horizon_target_date")
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(actual_data["horizon_target_date"], actual_data["actual_close"], label="Факт", linewidth=1.8, color="black")
for model_key, model_info in MODELS.items():
    plot_data = evaluation[evaluation["model_key"] == model_key].sort_values("horizon_target_date")
    ax.plot(
        plot_data["horizon_target_date"],
        plot_data["forecast_close"],
        label=model_info["label"],
        linewidth=1.2,
        alpha=0.85,
    )
ax.set_title("Фактические и прогнозные цены на горизонте 5 торговых дней")
ax.set_xlabel("Дата горизонта")
ax.set_ylabel("Цена")
ax.legend()
ax.grid(alpha=0.25)
plt.show()
            """
        ),
        markdown(
            """
## 8. Сравнение торговых стратегий

Доходности уже учитывают комиссию 5 базисных пунктов за смену позиции.
Коэффициент Шарпа рассчитан при нулевой безрисковой ставке и 252 периодах в год.
Для всех ML-стратегий используются одинаковые SMA 10/30 и правила исполнения.
            """
        ),
        code(
            """
formatted_metrics = metrics.copy()
percent_columns = [
    "total_return",
    "annualized_return",
    "annualized_volatility",
    "max_drawdown",
    "total_transaction_cost",
]
for column in percent_columns:
    formatted_metrics[column] = formatted_metrics[column].map(lambda value: f"{value:.2%}")
formatted_metrics["sharpe_ratio"] = formatted_metrics["sharpe_ratio"].map(lambda value: f"{value:.3f}")
display(formatted_metrics)

display(Image(filename=str(RESULTS_PATH / "equity_curves.png")))
display(Image(filename=str(RESULTS_PATH / "drawdowns.png")))
            """
        ),
        markdown("## 9. Автоматически сформированные выводы"),
        code(
            """
baseline = metrics.loc[metrics["strategy"] == "trend_baseline"].iloc[0]
buy_hold = metrics.loc[metrics["strategy"] == "buy_and_hold"].iloc[0]

print(f"Buy-and-hold: доходность {buy_hold['total_return']:.2%}, Sharpe {buy_hold['sharpe_ratio']:.3f}.")
print(f"SMA: доходность {baseline['total_return']:.2%}, Sharpe {baseline['sharpe_ratio']:.3f}.")
for model_key, model_info in MODELS.items():
    model_metrics = metrics.loc[metrics["strategy"] == f"trend_plus_{model_key}"].iloc[0]
    quality_row = forecast_quality.loc[forecast_quality["model_key"] == model_key].iloc[0]
    print(
        f"SMA + {model_info['label']}: доходность {model_metrics['total_return']:.2%}, "
        f"Sharpe {model_metrics['sharpe_ratio']:.3f}, просадка {model_metrics['max_drawdown']:.2%}."
    )
    if model_metrics["max_drawdown"] > baseline["max_drawdown"]:
        print(f"  {model_info['label']} уменьшила максимальную просадку относительно SMA.")
    else:
        print(f"  {model_info['label']} не уменьшила максимальную просадку относительно SMA.")
    if model_metrics["sharpe_ratio"] > baseline["sharpe_ratio"]:
        print(f"  {model_info['label']} улучшила Sharpe SMA-стратегии в этом примере.")
    else:
        print(f"  {model_info['label']} не улучшила Sharpe SMA-стратегии в этом примере.")

best_rmse = forecast_quality.sort_values("rmse").iloc[0]
best_sharpe_key = min(
    MODELS,
    key=lambda key: -metrics.loc[metrics["strategy"] == f"trend_plus_{key}", "sharpe_ratio"].iloc[0],
)
print(f"Меньший RMSE в этом примере: {best_rmse['model_label']} ({best_rmse['rmse']:.4f}).")
print(f"Больший Sharpe среди ML-стратегий: {MODELS[best_sharpe_key]['label']}.")
print("Качество ценового прогноза и экономическая эффективность стратегии оцениваются отдельно.")
print("Выводы относятся только к текущим данным и конфигурации и не прогнозируют будущую доходность.")
            """
        ),
        markdown(
            """
## 10. Ограничения и дальнейшая работа

- Результат получен на одном инструменте, одном периоде и одной конфигурации.
- Для CNYRUBF не моделируются фандинг, гарантийное обеспечение, лотность и
  вариационная маржа. Поэтому backtest иллюстрирует анализ ряда, а не полный
  расчёт торговли вечным фьючерсом.
- Точность направления и качество ценового прогноза не совпадают с экономической
  эффективностью стратегии.
- Следующие корректные расширения: несколько инструментов, разные рыночные
  периоды, заранее заданный анализ чувствительности и другие размеры моделей.

**Итог:** notebook демонстрирует воспроизводимое сравнение трёх моделей и способ
интерпретации результатов, но не доказывает прибыльность или универсальное
преимущество какой-либо модели.
            """
        ),
    ]

    notebook.cells = cells
    output = root / "notebooks" / "demo.ipynb"
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output)
    print(f"Notebook создан: {output}")


if __name__ == "__main__":
    main()
