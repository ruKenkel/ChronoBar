"""Загрузить дневную историю CNYRUBF из официального MOEX ISS в TXT."""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

BASE_URL = (
    "https://iss.moex.com/iss/history/engines/futures/markets/forts/"
    "securities/CNYRUBF.json"
)


def fetch_history() -> tuple[pd.DataFrame, int]:
    """Получить все страницы через системный curl с проверкой SSL."""
    rows: list[list[object]] = []
    columns: list[str] | None = None
    start = 0
    limit = 100
    total = 0

    while True:
        query = urlencode({"iss.meta": "off", "limit": limit, "start": start})
        url = f"{BASE_URL}?{query}"
        # В проверенном Windows-окружении curl корректно работает с SSL MOEX,
        # в отличие от urllib, которому недоступна локальная цепочка доверия.
        completed = subprocess.run(
            ["curl.exe", "--fail", "--silent", "--show-error", url],
            check=True,
            capture_output=True,
            timeout=45,
        )
        payload = json.loads(completed.stdout)

        history = payload["history"]
        columns = history["columns"]
        page = history["data"]
        rows.extend(page)
        cursor = payload.get("history.cursor", {}).get("data", [])
        if cursor:
            cursor_row = dict(zip(payload["history.cursor"]["columns"], cursor[0]))
            total = int(cursor_row["TOTAL"])
        if not page or (total and len(rows) >= total):
            break
        start += len(page)
        time.sleep(0.15)

    if not rows or columns is None:
        raise RuntimeError("MOEX ISS вернул пустую историю CNYRUBF")
    if total and len(rows) != total:
        raise RuntimeError(f"Загружено {len(rows)} строк вместо {total}")
    return pd.DataFrame(rows, columns=columns), total


def main() -> None:
    """Сохранить SETTLEPRICE как close и метаданные в начале TXT."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/CNYRUBF.txt"))
    args = parser.parse_args()

    history, total = fetch_history()
    required = {"TRADEDATE", "SECID", "CLOSE", "SETTLEPRICE", "VOLUME"}
    missing = required.difference(history.columns)
    if missing:
        raise RuntimeError(f"MOEX ISS не вернул колонки: {sorted(missing)}")

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(history["TRADEDATE"], format="%Y-%m-%d"),
            "ticker": history["SECID"].astype(str),
            # Для фьючерса дневной расчёт используем по расчётной цене клиринга.
            "close": pd.to_numeric(history["SETTLEPRICE"], errors="coerce"),
            "last_close": pd.to_numeric(history["CLOSE"], errors="coerce"),
            "volume": pd.to_numeric(history["VOLUME"], errors="coerce"),
        }
    ).sort_values("date")
    if frame[["date", "ticker", "close"]].isna().any().any():
        raise RuntimeError("В датах или расчётных ценах есть пропуски")
    if frame.duplicated(["ticker", "date"]).any():
        raise RuntimeError("MOEX ISS вернул повторяющиеся торговые даты")
    if (frame["close"] <= 0).any():
        raise RuntimeError("Расчётные цены должны быть положительными")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    downloaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata = (
        "# Source: Moscow Exchange ISS, official daily futures history\n"
        f"# Endpoint: {BASE_URL}\n"
        "# Instrument: CNYRUBF, perpetual CNY/RUB futures\n"
        "# close: SETTLEPRICE; last_close: CLOSE; volume: daily contracts\n"
        f"# Downloaded UTC: {downloaded_at}\n"
        f"# Rows: {len(frame)}; expected total: {total}\n"
    )
    with args.output.open("w", encoding="utf-8", newline="") as file:
        file.write(metadata)
        frame.to_csv(file, sep="\t", index=False, date_format="%Y-%m-%d")

    print(f"Сохранено наблюдений: {len(frame)}")
    print(f"Период: {frame['date'].min().date()} — {frame['date'].max().date()}")
    print(f"Файл: {args.output.resolve()}")


if __name__ == "__main__":
    main()
