"""Запуск одного процесса Uvicorn."""

from __future__ import annotations

import uvicorn

from robot_platform.api.app import create_app
from robot_platform.composition import ManualStack
from robot_platform.config import AppConfig


def serve(stack: ManualStack, config: AppConfig) -> None:
    """Слушает адрес из конфигурации одним worker, пока процесс не остановят."""
    app = create_app(stack, shutdown_budget_s=config.shutdown_budget_s)
    uvicorn.run(
        app,
        host=config.api.host,
        port=config.api.port,
        workers=1,
        log_level="info",
        access_log=False,
    )
