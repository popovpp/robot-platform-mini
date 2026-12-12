"""Живой вызов Qwen. Обычный pytest его не запускает, отсутствие файла — пропуск."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from robot_platform.inference.backend import TextBackend
from robot_platform.inference.config import LlmConfig, load_models_config
from robot_platform.inference.llama_backend import create_llama_backend
from robot_platform.inference.manager import ModelManager

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.smoke
def test_qwen_loads_once_and_skips_the_reasoning_block() -> None:
    """Один runtime отвечает без блока reasoning. Повторной загрузки нет."""
    config = load_models_config(ROOT / "configs" / "models.yaml")
    model_file = ROOT / config.llm.model_path
    if not model_file.is_file():
        pytest.skip("нет файла модели")
    try:
        importlib.import_module("llama_cpp")
    except ImportError:
        pytest.skip("llama_cpp не установлен")
    calls = 0

    def factory(llm: LlmConfig, path: Path) -> TextBackend:
        """Считает, сколько раз процесс создаёт Llama."""
        nonlocal calls
        del llm
        calls += 1
        return create_llama_backend(config.llm, path)

    manager = ModelManager.open(config.llm, model_file, factory)
    assert manager.ready is True
    assert calls == 1
    assert manager.backend is not None
    text = manager.backend.complete("Ответь одним словом: ok", max_tokens=16)
    assert calls == 1
    assert "<think>" not in text.lower()
    manager.close()
