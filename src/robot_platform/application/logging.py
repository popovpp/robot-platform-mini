"""Одна JSON-строка журнала с дополнительными полями снимка."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from enum import Enum
from uuid import UUID


def log_json(component: str, message: str, **fields: object) -> None:
    """Пишет INFO-запись компонента. Поля попадут в ту же JSON-строку."""
    logging.getLogger(f"robot_platform.{component}").info(
        message,
        extra={"component": component, "fields": _plain(fields)},
    )


def _plain(fields: Mapping[str, object]) -> dict[str, object]:
    """Оставляет в полях только значения, которые json умеет записать."""
    return {key: _value(value) for key, value in fields.items()}


def _value(value: object) -> object:
    """Приводит UUID и перечисление к строке, остальное отдаёт как есть."""
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    return value
