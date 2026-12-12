"""Точка входа процесса: python -m robot_platform --config configs/app.yaml."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from robot_platform.api.server import serve
from robot_platform.application.runner import run_core_profile
from robot_platform.bootstrap import build_runtime, load_config, logger
from robot_platform.composition import build_manual_stack
from robot_platform.config import Profile
from robot_platform.inference.wiring import attach_text_profile


def main(argv: list[str] | None = None, *, mode: str | None = None) -> int:
    """Загружает конфигурацию и для core ведёт план до терминальной задачи.

    Успешный core возвращает 0. Неуспешная задача возвращает 1.
    Профиль voice возвращает 2: он ещё не реализован.
    mode подменяет режим часов из simulator.yaml. Командная строка его не задаёт.
    """
    parser = argparse.ArgumentParser(prog="robot_platform")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--profile", choices=[item.value for item in Profile], default=None
    )
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--fail-lidar-after", default=None)
    args = parser.parse_args(argv)

    selected = Profile(args.profile) if args.profile is not None else None
    runtime = build_runtime(load_config(args.config, profile=selected))
    log = logger()
    if runtime.config.profile is Profile.VOICE:
        log.error("profile voice is not implemented")
        return 2

    config_path = args.config.expanduser().resolve()
    repo_root = config_path.parent.parent
    stack = build_manual_stack(repo_root, runtime.config, mode=mode)
    if runtime.config.profile is Profile.TEXT:
        stack = attach_text_profile(stack, repo_root, runtime.config)
    if args.plan is not None or args.fail_lidar_after is not None:
        plan_path = (
            args.plan or repo_root / "configs" / "plans" / "inspect_eastern_wing.json"
        )
        return asyncio.run(
            run_core_profile(
                stack,
                plan_path,
                fail_lidar_after=args.fail_lidar_after,
            )
        )
    serve(stack, runtime.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
