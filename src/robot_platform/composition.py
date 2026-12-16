"""Сборка ручного профиля core для тестов и будущего запуска."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robot_platform.voice.session import VoiceSession

from robot_platform.adapters.simulator_adapter import SimulatorAdapter
from robot_platform.agent.planner import TextPlanner
from robot_platform.application.control_gate import ControlGate
from robot_platform.application.platform import Application
from robot_platform.config import AppConfig
from robot_platform.domain.world import World
from robot_platform.inference.manager import ModelManager
from robot_platform.inference.scheduler import Scheduler
from robot_platform.infrastructure.event_bus import EventBus
from robot_platform.navigation.service import NavigationService
from robot_platform.safety.config import load_safety_config
from robot_platform.safety.guard import SafetyGuard
from robot_platform.simulator.config import (
    load_navigation_config,
    load_simulator_config,
)
from robot_platform.simulator.engine import Simulator
from robot_platform.simulator.loader import load_world


@dataclass(frozen=True)
class ManualStack:
    """Симулятор, Safety, адаптер и навигация, связанные одним миром."""

    world: World
    simulator: Simulator
    safety: SafetyGuard
    adapter: SimulatorAdapter
    navigation: NavigationService
    application: Application
    bus: EventBus
    gate: ControlGate
    planner: TextPlanner | None = None
    scheduler: Scheduler | None = None
    manager: ModelManager | None = None
    model_ready: bool = True
    voice: VoiceSession | None = None


def build_manual_stack(
    repo_root: Path,
    config: AppConfig | None = None,
    *,
    mode: str | None = None,
) -> ManualStack:
    """Собирает мир, симулятор, Safety, адаптер, навигацию и Application.

    mode подменяет режим часов из simulator.yaml. Командная строка его не задаёт.
    """
    if config is None:
        simulator_path = repo_root / "configs" / "simulator.yaml"
        navigation_path = repo_root / "configs" / "navigation.yaml"
        safety_path = repo_root / "configs" / "safety.yaml"
        world_path = repo_root / "configs" / "worlds" / "construction_site.json"
    else:
        simulator_path = repo_root / config.configs.simulator
        navigation_path = repo_root / config.configs.navigation
        safety_path = repo_root / config.configs.safety
        world_path = repo_root / config.configs.world
    simulator_config = load_simulator_config(simulator_path)
    if mode is not None:
        simulator_config = simulator_config.model_validate(
            {**simulator_config.model_dump(), "mode": mode}
        )
    navigation_config = load_navigation_config(navigation_path)
    safety_config = load_safety_config(safety_path)
    world = load_world(world_path, robot_radius_m=simulator_config.robot_radius_m)
    simulator = Simulator(world, simulator_config)
    bus = EventBus()
    gate = ControlGate()
    adapter = SimulatorAdapter(simulator, safety_config, bus)
    safety = adapter.safety
    navigation = NavigationService(
        world,
        navigation_config,
        simulator_config,
        adapter,
        adapter,
        adapter,
        safety,
        gate,
    )
    application = Application(world, adapter, navigation, safety)
    return ManualStack(
        world=world,
        simulator=simulator,
        safety=safety,
        adapter=adapter,
        navigation=navigation,
        application=application,
        bus=bus,
        gate=gate,
    )
