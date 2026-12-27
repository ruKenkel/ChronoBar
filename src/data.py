"""Загрузка и проверка финансовых временных рядов из локального TXT-файла."""

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"date", "ticker", "close"}


def _normalise_column(name: str) -> str:
    """Привести имя колонки к виду ``date``, ``ticker`` или ``close``."""
    return name.strip().lower().strip("<>").replace(" ", "_")


def _parse_dates(values: pd.Series) -> pd.Series:
    """Распознать ISO-даты и распространённые форматы экспорта котировок."""
    text = values.astype(str).str.strip()
    formats = ("%Y-%m-%d", "%Y%m%d", "%d.%m.%Y", "%d/%m/%Y", "%Y/%m/%d")
    for date_format in formats:
        parsed = pd.to_datetime(text, format=date_format, errors="coerce")
        if parsed.notna().all():
            return parsed
    parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    if parsed.isna().any():
        bad_rows = values.index[parsed.isna()].tolist()[:5]
        raise ValueError(f"Не удалось распознать даты в строках: {bad_rows}")
    return parsed


def load_prices_txt(
    path: str | Path,
    default_ticker: str | None = None,
    close_column: str = "close",
) -> pd.DataFrame:
    """Загрузить котировки из TXT с автоматическим определением разделителя.

    Поддерживаются табуляция, запятая, точка с запятой и пробельный разделитель.
    Обязательны дата и цена закрытия. Если колонки ticker нет, используется
    ``default_ticker`` или имя файла. Строки после символа ``#`` считаются
    комментариями. Поддерживаются имена колонок вида ``<DATE>`` и ``<CLOSE>``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"TXT-файл не найден: {path.resolve()}")

    try:
        frame = pd.read_csv(
            path,
            sep=None,
            engine="python",
            encoding="utf-8-sig",
            comment="#",
            skipinitialspace=True,
        )
    except Exception as exc:
        raise ValueError(f"Не удалось прочитать TXT-файл {path}: {exc}") from exc

    if frame.empty:
        raise ValueError(f"TXT-файл не содержит наблюдений: {path}")

    frame.columns = [_normalise_column(column) for column in frame.columns]
    requested_close = _normalise_column(close_column)
    if requested_close not in frame.columns:
        alternatives = [c for c in ("adj_close", "adjclose", "adjusted_close") if c in frame]
        if requested_close == "close" and alternatives:
            requested_close = alternatives[0]
        else:
            raise ValueError(
                f"Нет колонки цены '{close_column}'. Доступны: {list(frame.columns)}"
            )
    if "date" not in frame.columns:
        raise ValueError(f"Нет колонки даты 'date'. Доступны: {list(frame.columns)}")

    if "ticker" not in frame.columns:
        frame["ticker"] = default_ticker or path.stem

    result = frame[["date", "ticker", requested_close]].copy()
    result = result.rename(columns={requested_close: "close"})
    result["date"] = _parse_dates(result["date"])
    result["ticker"] = result["ticker"].astype(str).str.strip()

    close_text = result["close"].astype(str).str.strip().str.replace(",", ".", regex=False)
    result["close"] = pd.to_numeric(close_text, errors="coerce")
    return validate_prices(result)


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Проверить схему, дубликаты, пропуски, сортировку и положительные цены."""
    missing = REQUIRED_COLUMNS.difference(prices.columns)
    if missing:
        raise ValueError(f"Отсутствуют обязательные колонки: {sorted(missing)}")

    result = prices.copy()
    if result.empty:
        raise ValueError("Набор котировок пуст")
    if result[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("В дате, тикере или цене закрытия есть пропуски")
    if (result["ticker"].astype(str).str.strip() == "").any():
        raise ValueError("Обнаружены пустые обозначения тикеров")
    if not np.isfinite(result["close"].to_numpy(dtype=float)).all():
        raise ValueError("Цены закрытия должны быть конечными числами")
    if (result["close"] <= 0).any():
        raise ValueError("Цены закрытия должны быть строго положительными")
    if result.duplicated(["ticker", "date"]).any():
        raise ValueError("Обнаружены повторы пары ticker + date")

    result["ticker"] = result["ticker"].astype(str).str.strip()
    return result.sort_values(["ticker", "date"]).reset_index(drop=True)


def calculate_test_start(n: int, test_fraction: float, context_length: int) -> int:
    """Вернуть индекс первой даты теста с учётом необходимого контекста."""
    if n < 3:
        raise ValueError("Для эксперимента нужно не менее трёх наблюдений")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction должен находиться между 0 и 1")
    if context_length < 2:
        raise ValueError("context_length должен быть не меньше 2")

    start = max(int(n * (1 - test_fraction)), context_length)
    if start >= n:
        raise ValueError(
            "Недостаточно наблюдений: контекст не оставляет тестового периода"
        )
    return start


def get_test_start_dates(
    prices: pd.DataFrame, test_fraction: float, context_length: int
) -> dict[str, pd.Timestamp]:
    """Определить первую тестовую дату отдельно для каждого инструмента."""
    starts: dict[str, pd.Timestamp] = {}
    for ticker, group in prices.groupby("ticker", sort=True):
        group = group.sort_values("date")
        start = calculate_test_start(len(group), test_fraction, context_length)
        starts[str(ticker)] = pd.Timestamp(group.iloc[start]["date"])
    return starts
