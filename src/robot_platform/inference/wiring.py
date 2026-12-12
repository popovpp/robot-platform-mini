"""Подключает профиль text к уже собранному стеку core."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from robot_platform.agent.planner import TextPlanner
from robot_platform.composition import ManualStack
from robot_platform.config import AppConfig
from robot_platform.inference.config import load_models_config
from robot_platform.inference.llama_backend import create_llama_backend
from robot_platform.inference.manager import ModelManager
from robot_platform.inference.scheduler import Scheduler


def attach_text_profile(
    stack: ManualStack, repo_root: Path, config: AppConfig
) -> ManualStack:
    """Добавляет планировщик, если GGUF читается. Иначе профиль остаётся неготовым.

    Сервер при этом может слушать: готовность ответит 503. Сеть не открывается.
    """
    models = load_models_config(repo_root / config.configs.models)
    manager = ModelManager.open(
        models.llm,
        repo_root / models.llm.model_path,
        create_llama_backend,
    )
    if not manager.ready or manager.backend is None:
        return replace(stack, manager=manager, model_ready=False)
    scheduler = Scheduler(models.scheduler, manager.backend)
    planner = TextPlanner(
        scheduler,
        stack.world,
        max_tokens=models.llm.plan_max_tokens,
        timeout_s=models.scheduler.request_timeout_s,
    )
    return replace(
        stack,
        planner=planner,
        scheduler=scheduler,
        manager=manager,
        model_ready=True,
    )
