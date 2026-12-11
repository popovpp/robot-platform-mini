"""Загрузка проверенной конфигурации и подготовка журналирования процесса."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from robot_platform.config import AppConfig, Profile, read_app_config


class JsonFormatter(logging.Formatter):
    """Пишет одну запись журнала строкой JSON с временем UTC."""

    def format(self, record: logging.LogRecord) -> str:
        """Собирает время, уровень, компонент и текст сообщения."""
        payload: dict[str, object] = {
            "time": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "component": getattr(record, "component", record.name),
            "message": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            for key, value in fields.items():
                if key not in payload:
                    payload[key] = value
        return json.dumps(payload, ensure_ascii=False)


@dataclass(frozen=True)
class Runtime:
    """Минимальный объект запуска: уже проверенная конфигурация приложения."""

    config: AppConfig


def load_config(path: Path, *, profile: Profile | None = None) -> AppConfig:
    """Читает YAML и применяет необязательное переопределение профиля."""
    return read_app_config(path, profile=profile)


def configure_logging(config: AppConfig) -> None:
    """Настраивает корневой журнал по уровню и формату из конфигурации."""
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(config.logging.level)
    handler = logging.StreamHandler()
    if config.logging.json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    root.addHandler(handler)


def build_runtime(config: AppConfig) -> Runtime:
    """Включает журнал и возвращает объект запуска с этой конфигурацией."""
    configure_logging(config)
    return Runtime(config=config)


def logger() -> logging.LoggerAdapter[logging.Logger]:
    """Возвращает журнал компонента bootstrap."""
    return logging.LoggerAdapter(
        logging.getLogger("robot_platform.bootstrap"),
        {"component": "bootstrap"},
    )
