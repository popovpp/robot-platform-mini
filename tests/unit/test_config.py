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
    assert config.configs.voice == "configs/voice.yaml"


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


def test_text_profile_without_model_does_not_serve(tmp_path: Path) -> None:
    """Нет GGUF: профиль text неготов и загрузчик модели не вызывается."""
    from robot_platform.composition import build_manual_stack
    from robot_platform.config import AppConfig, ConfigPaths
    from robot_platform.inference.wiring import attach_text_profile

    yaml_path = tmp_path / "models.yaml"
    yaml_path.write_text(
        """
llm:
  model_path: missing/Qwen3-1.7B-Q4_K_M.gguf
  n_threads: 2
  n_ctx: 2048
  n_batch: 128
  n_gpu_layers: 0
  plan_max_tokens: 384
  response_max_tokens: 96
scheduler:
  max_concurrent_inference: 1
  queue_size: 10
  request_timeout_s: 15
""",
        encoding="utf-8",
    )
    config = AppConfig(
        profile=Profile.TEXT,
        configs=ConfigPaths(
            simulator="configs/simulator.yaml",
            navigation="configs/navigation.yaml",
            safety="configs/safety.yaml",
            models=str(yaml_path),
            world="configs/worlds/construction_site.json",
        ),
    )
    stack = attach_text_profile(
        build_manual_stack(REPO_ROOT, config, mode="manual"),
        REPO_ROOT,
        config,
    )
    assert stack.model_ready is False
    assert stack.planner is None
    assert stack.manager is not None
    assert stack.manager.loads == 0
    assert stack.manager.backend is None


def test_cli_profile_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Аргумент --profile важнее переменной окружения."""
    monkeypatch.setenv("ROBOT_PLATFORM_PROFILE", "core")
    config = load_config(APP_YAML, profile=Profile.VOICE)
    assert config.profile is Profile.VOICE
