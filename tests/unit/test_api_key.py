"""Чтение ключа API из локального .env."""

from __future__ import annotations

from pathlib import Path

import pytest

from robot_platform.api.auth import key_matches, read_api_key


def test_read_api_key_takes_the_last_value(tmp_path: Path) -> None:
    """Комментарии и чужие строки пропускаются. Кавычки снимаются."""
    path = tmp_path / ".env"
    path.write_text(
        "# comment\nOTHER=nope\nROBOT_PLATFORM_API_KEY=\n"
        'ROBOT_PLATFORM_API_KEY="local-secret"\n',
        encoding="utf-8",
    )

    assert read_api_key(path) == "local-secret"


def test_missing_file_and_empty_key_are_rejected(tmp_path: Path) -> None:
    """Нет файла или пустое значение не даёт пустить сервер."""
    missing = tmp_path / ".env"
    with pytest.raises(FileNotFoundError):
        read_api_key(missing)

    missing.write_text("ROBOT_PLATFORM_API_KEY=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ROBOT_PLATFORM_API_KEY is empty"):
        read_api_key(missing)


def test_key_match_rejects_a_missing_header() -> None:
    """Пустой заголовок не совпадает даже с непустым ключом."""
    assert key_matches(None, "local-secret") is False
    assert key_matches("local-secret", "local-secret") is True
    assert key_matches("other", "local-secret") is False
