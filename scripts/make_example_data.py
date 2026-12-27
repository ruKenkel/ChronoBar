"""Создать синтетический TXT для проверки pipeline без реальных котировок."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    """Сгенерировать детерминированный ряд и сохранить его с табуляцией."""
    rng = np.random.default_rng(42)
    n = 420
    time = np.arange(n)
    log_price = (
        np.log(100.0)
        + 0.0004 * time
        + 0.04 * np.sin(time / 15.0)
        + np.cumsum(rng.normal(0.0, 0.006, n))
    )
    frame = pd.DataFrame(
        {
            "date": pd.bdate_range("2022-01-03", periods=n),
            "ticker": "SYNTHETIC",
            "close": np.exp(log_price).round(4),
        }
    )
    output = Path(__file__).resolve().parents[1] / "data" / "prices.example.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, sep="\t", index=False, date_format="%Y-%m-%d")
    print(f"Синтетический пример сохранён: {output}")


if __name__ == "__main__":
    main()
