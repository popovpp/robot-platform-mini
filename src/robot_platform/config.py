"""Конфигурация приложения, которая проверяется один раз при старте."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

_yaml_path: ContextVar[Path | None] = ContextVar(
    "robot_platform_yaml_path", default=None
)


class Profile(StrEnum):
    """Профиль запуска: core без моделей, text с LLM, voice с голосом."""

    CORE = "core"
    TEXT = "text"
    VOICE = "voice"


class ConfigPaths(BaseModel):
    """Пути к остальным файлам конфигурации относительно корня репозитория."""

    model_config = ConfigDict(extra="forbid")

    simulator: str
    navigation: str
    safety: str
    models: str
    world: str
    voice: str = "configs/voice.yaml"


class ApiConfig(BaseModel):
    """Адрес REST API. Его слушает один worker Uvicorn."""

    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class LoggingConfig(BaseModel):
    """Уровень и формат журнала. В YAML поле называется json."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    level: str = "INFO"
    json_output: bool = Field(default=True, alias="json")

    @field_validator("level")
    @classmethod
    def known_level(cls, value: str) -> str:
        """Приводит имя уровня к верхнему регистру и отклоняет неизвестное."""
        normalized = value.upper()
        if normalized not in logging.getLevelNamesMapping():
            raise ValueError(f"unknown logging level: {value}")
        return normalized


class AppConfig(BaseSettings):
    """Итоговая конфигурация.

    Приоритет источников: аргументы конструктора, переменные ROBOT_PLATFORM_*,
    файл YAML, затем значения по умолчанию.
    """

    model_config = SettingsConfigDict(
        env_prefix="ROBOT_PLATFORM_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    profile: Profile = Profile.CORE
    configs: ConfigPaths
    api: ApiConfig = Field(default_factory=ApiConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    shutdown_budget_s: float = Field(default=10, gt=0)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Подключает аргументы, окружение и YAML. Файлы dotenv не читаются."""
        del dotenv_settings, file_secret_settings
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        yaml_path = _yaml_path.get()
        if yaml_path is not None:
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_path))
        return tuple(sources)


def read_app_config(path: Path, *, profile: Profile | None = None) -> AppConfig:
    """Читает файл конфигурации. profile заменяет значение из YAML и окружения."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    token = _yaml_path.set(resolved)
    try:
        if profile is None:
            return AppConfig()
        return AppConfig(profile=profile)
    finally:
        _yaml_path.reset(token)


class YamlConfigSettingsSource(PydanticBaseSettingsSource):
    """Источник настроек pydantic, который один раз читает YAML-файл."""

    def __init__(self, settings_cls: type[BaseSettings], yaml_path: Path) -> None:
        """Запоминает путь к файлу. Содержимое читается при первом обращении."""
        super().__init__(settings_cls)
        self.yaml_path = yaml_path
        self._data: dict[str, Any] | None = None

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> tuple[Any, str, bool]:
        """Возвращает одно поле и признак того, что оно задано в файле."""
        del field
        data = self._read()
        if field_name not in data:
            return None, field_name, False
        return data[field_name], field_name, True

    def __call__(self) -> dict[str, Any]:
        """Возвращает весь документ как словарь настроек."""
        return self._read()

    def _read(self) -> dict[str, Any]:
        """Читает YAML и проверяет, что корень документа — словарь."""
        if self._data is None:
            loaded = yaml.safe_load(self.yaml_path.read_text(encoding="utf-8"))
            if loaded is None:
                loaded = {}
            if not isinstance(loaded, dict):
                raise ValueError(f"config file must be a mapping: {self.yaml_path}")
            self._data = loaded
        return self._data
