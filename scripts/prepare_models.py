"""Проверяет, что GGUF уже лежит в каталоге модели. Сеть не открывает."""

from __future__ import annotations

import sys
from pathlib import Path

from robot_platform.inference.files import check_model

_MODEL = Path("models/llm/Qwen3-1.7B-Q4_K_M.gguf")


def main() -> int:
    """Проверяет путь относительно корня репозитория."""
    root = Path(__file__).resolve().parents[1]
    return check_model(root / _MODEL)


if __name__ == "__main__":
    sys.exit(main())
