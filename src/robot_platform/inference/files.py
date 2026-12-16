"""Проверка локального файла модели. Скачивания здесь нет."""

from __future__ import annotations

from pathlib import Path


def check_model(path: Path) -> int:
    """Печатает, где должен лежать файл, и возвращает 0, только если он на месте."""
    if path.is_file():
        print(f"модель на месте: {path}")
        return 0
    print(f"положите Qwen3-1.7B-Q4_K_M.gguf в каталог {path.parent}")
    return 1


def check_present(path: Path, label: str) -> int:
    """Возвращает 0, если локальный файл или каталог модели уже есть."""
    if path.exists():
        print(f"{label} на месте: {path}")
        return 0
    print(f"положите {label} в {path}")
    return 1
