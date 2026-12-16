"""Локальный runtime llama.cpp. Модуль открывает только уже лежащий GGUF."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import Any

from robot_platform.application.logging import log_json
from robot_platform.domain.errors import DomainError
from robot_platform.inference.backend import TextBackend
from robot_platform.inference.config import LlmConfig
from robot_platform.inference.grammar import PLAN_JSON_SCHEMA

_SYSTEM = "Reply with only the requested text. Do not write a reasoning block."


class LlamaBackend:
    """Один процессный Llama. Повторный конструктор на запрос не вызывается."""

    def __init__(self, llm: LlmConfig, model_file: Path) -> None:
        """Создаёт runtime по локальному пути. Сеть не используется."""
        module = importlib.import_module("llama_cpp")
        llama_cls: Any = module.Llama
        self._model: Any = llama_cls(
            model_path=str(model_file),
            n_ctx=llm.n_ctx,
            n_threads=llm.n_threads,
            n_batch=llm.n_batch,
            n_gpu_layers=llm.n_gpu_layers,
            verbose=False,
        )

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        """Генерирует ответ. Chat template выключает reasoning-блок Qwen."""
        handler: Any = self._model.chat_handler or self._model._chat_handlers.get(
            self._model.chat_format
        )
        started = time.perf_counter()
        if handler is None:
            raise DomainError("у модели нет chat template")
        result: Any = handler(
            llama=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_object",
                "schema": PLAN_JSON_SCHEMA,
            },
            max_tokens=max_tokens,
            temperature=0.0,
            enable_thinking=False,
        )

        choice = result["choices"][0]
        content: Any = result["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise DomainError(
                "модель не вернула текст: "
                f"finish_reason={choice.get('finish_reason')}, "
                f"usage={result.get('usage')}"
            )

        inference_time = time.perf_counter() - started
        command = prompt.rsplit("Command:", 1)[-1].strip()
        try:
            logged: object = json.loads(content)
        except json.JSONDecodeError:
            logged = content
        log_json(
            "inference",
            "LLM diagnostics",
            prompt_characters=len(prompt),
            command=command.splitlines()[0] if command else "",
            response=logged,
            inference_s=round(inference_time, 2),
            usage=result.get("usage"),
            finish_reason=choice.get("finish_reason"),
        )

        return content

    def close(self) -> None:
        """Отпускает контекст, если binding это умеет."""
        closer: Any = getattr(self._model, "close", None)
        if closer is not None:
            closer()


def create_llama_backend(llm: LlmConfig, model_file: Path) -> TextBackend:
    """Собирает backend. Импорт llama_cpp происходит здесь, не в домене."""
    return LlamaBackend(llm, model_file)
