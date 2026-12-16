"""Один runtime на процесс. Повторный запрос модель заново не грузит."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from robot_platform.application.logging import log_json
from robot_platform.inference.backend import TextBackend
from robot_platform.inference.config import LlmConfig


class ModelManager:
    """Держит загруженный backend до штатной остановки процесса."""

    def __init__(self, backend: TextBackend | None, *, ready: bool, loads: int) -> None:
        """Запоминает уже созданный runtime. Сам файл здесь не открывает."""
        self.backend = backend
        self.ready = ready
        self.loads = loads

    @classmethod
    def open(
        cls,
        llm: LlmConfig,
        model_file: Path,
        factory: Callable[[LlmConfig, Path], TextBackend],
    ) -> ModelManager:
        """Проверяет файл и один раз создаёт runtime.

        Отсутствующий файл фабрику не вызывает и сеть не открывает.
        Первый прогон модели делает команда прогрева при запуске сервера.
        """
        if not model_file.is_file():
            log_json("inference", "файл модели не найден", path=str(model_file))
            return cls(None, ready=False, loads=0)
        backend: TextBackend | None = None
        try:
            backend = factory(llm, model_file)
        except Exception as exc:  # noqa: BLE001
            log_json("inference", "модель не загрузилась", error=type(exc).__name__)
            if backend is not None:
                backend.close()
            return cls(None, ready=False, loads=0)
        return cls(backend, ready=True, loads=1)

    def close(self) -> None:
        """Отпускает runtime. После SHUTDOWN_TIMEOUT этот метод не вызывается."""
        if self.backend is not None:
            self.backend.close()
            self.backend = None
