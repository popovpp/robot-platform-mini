"""Проверки загрузки конфигурации и кодов выхода точки входа."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from robot_platform.__main__ import main
from robot_platform.bootstrap import load_config
from robot_platform.config import Profile

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_YAML = REPO_ROOT / "configs" / "app.yaml"


def test_app_yaml_loads_core_profile() -> None:
    """Рабочий app.yaml даёт профиль core, порт 8000 и путь к миру."""
    config = load_config(APP_YAML)

    assert config.profile is Profile.CORE
    assert config.api.host == "127.0.0.1"
    assert config.api.port == 8000
    assert config.shutdown_budget_s == 10
    assert config.configs.world == "configs/worlds/construction_site.json"


def test_unknown_profile_is_rejected(tmp_path: Path) -> None:
    """Имя профиля вне core, text и voice отклоняется."""
    path = tmp_path / "app.yaml"
    path.write_text(
        APP_YAML.read_text(encoding="utf-8").replace(
            "profile: core", "profile: banana"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_config(path)


def test_extra_field_is_rejected(tmp_path: Path) -> None:
    """Неизвестное поле в YAML не проходит проверку."""
    path = tmp_path / "app.yaml"
    path.write_text(
        APP_YAML.read_text(encoding="utf-8") + "\nunexpected: true\n", encoding="utf-8"
    )

    with pytest.raises(ValidationError):
        load_config(path)


def test_environment_overrides_yaml_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """Переменная ROBOT_PLATFORM_API__PORT заменяет порт из YAML."""
    monkeypatch.setenv("ROBOT_PLATFORM_API__PORT", "9000")

    config = load_config(APP_YAML)

    assert config.api.port == 9000
    assert config.profile is Profile.CORE


def test_core_profile_exits_successfully() -> None:
    """Одноразовый прогон core в режиме fast завершается кодом 0."""
    plan = REPO_ROOT / "configs" / "plans" / "hop_and_return.json"
    assert main(["--config", str(APP_YAML), "--plan", str(plan)], mode="fast") == 0


def test_profile_text_is_not_a_successful_start(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Профиль text не считается успешным стартом и сообщает, что не реализован."""
    exit_code = main(["--config", str(APP_YAML), "--profile", "text"])

    assert exit_code == 2
    captured = capsys.readouterr()
    assert "profile text is not implemented" in captured.err


def test_cli_profile_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Аргумент --profile важнее переменной окружения."""
    monkeypatch.setenv("ROBOT_PLATFORM_PROFILE", "core")

    assert main(["--config", str(APP_YAML), "--profile", "voice"]) == 2
