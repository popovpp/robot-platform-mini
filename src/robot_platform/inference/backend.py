"""Порт синхронной генерации текста. Домен llama не импортирует."""

from __future__ import annotations

from typing import Protocol


class TextBackend(Protocol):
    """Один уже загруженный runtime. Вызов блокирует поток, не event loop."""

    def complete(self, prompt: str, *, max_tokens: int) -> str:
        """Возвращает сырой текст ответа модели."""

    def warmup(self) -> None:
        """Делает короткий вызов, чтобы первый запрос не платил за инициализацию."""

    def close(self) -> None:
        """Отпускает runtime после штатного завершения процесса."""
