"""Ключ REST из локального .env. Значение в журнал не пишется."""

from __future__ import annotations

import secrets
from pathlib import Path

ENV_NAME = "ROBOT_PLATFORM_API_KEY"
HEADER_NAME = "X-API-Key"


def read_api_key(path: Path) -> str:
    """Возвращает ключ. Нет файла или значения — сервер не слушает порт."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    found = ""
    for raw_line in resolved.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != ENV_NAME:
            continue
        found = _unquote(value.strip())
    if not found:
        raise ValueError(f"{ENV_NAME} is empty")
    return found


def key_matches(presented: str | None, expected: str) -> bool:
    """Сравнивает заголовок с ключом. Пустой заголовок не подходит."""
    if presented is None or not expected:
        return False
    return secrets.compare_digest(presented, expected)


def _unquote(value: str) -> str:
    """Снимает одну пару кавычек вокруг значения."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value
