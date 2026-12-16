"""Проверяет, что локальные модели уже лежат в каталоге. Сеть не открывает."""

from __future__ import annotations

import sys
from pathlib import Path

from robot_platform.inference.files import check_model, check_present

_LLM = Path("models/llm/Qwen3-1.7B-Q4_K_M.gguf")
_ASR = Path("models/asr/whisper-tiny")
_TTS = Path("models/tts/en/en_US-lessac-medium.onnx")
_TTS_CONFIG = Path("models/tts/en/en_US-lessac-medium.onnx.json")


def main() -> int:
    """Проверяет пути относительно корня репозитория."""
    root = Path(__file__).resolve().parents[1]
    codes = [
        check_model(root / _LLM),
        check_present(root / _ASR, "Whisper Tiny"),
        check_present(root / _TTS, "Piper"),
        check_present(root / _TTS_CONFIG, "конфиг Piper"),
    ]
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
