"""Выполнить demo.ipynb и сохранить выводы для просмотра без запуска."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


def main() -> None:
    """Запустить ячейки от корня проекта и записать исполненный notebook."""
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks" / "demo.ipynb"
    notebook = nbf.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    )
    try:
        client.execute()
    finally:
        # Сохраняем успешные выводы даже при ошибке в одной из последних ячеек.
        nbf.write(notebook, path)
    print(f"Notebook выполнен и сохранён: {path}")


if __name__ == "__main__":
    main()
