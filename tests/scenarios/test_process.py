"""Журнал запущенного процесса: успешный прогон и остановка у eastern_entrance."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from robot_platform.__main__ import main

ROOT = Path(__file__).resolve().parents[2]
APP_YAML = ROOT / "configs" / "app.yaml"


def _records(stderr: str) -> list[dict[str, object]]:
    """Разбирает JSON-строки журнала."""
    records = []
    for line in stderr.splitlines():
        if line.startswith("{"):
            loaded = json.loads(line)
            if isinstance(loaded, dict):
                records.append(loaded)
    return records


def test_process_log_follows_the_route_back_to_base(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Успешный процесс пишет seed и tick до возвращения на базу."""
    plan = ROOT / "configs" / "plans" / "inspect_eastern_wing.json"
    assert main(["--config", str(APP_YAML), "--plan", str(plan)]) == 0
    records = _records(capsys.readouterr().err)
    messages = [item["message"] for item in records]
    assert "run started" in messages
    started = next(item for item in records if item["message"] == "run started")
    assert started["seed"] == 1
    assert "command accepted" in messages
    assert "waypoint reached" in messages
    reached = [
        item["waypoint_id"] for item in records if item["message"] == "waypoint reached"
    ]
    assert reached[0] == "eastern_entrance"
    assert reached[-1] == "base"
    terminal = next(item for item in records if item["message"] == "task terminal")
    assert terminal["status"] == "COMPLETED"
    _assert_route_ticks(records)


def test_process_log_stops_at_eastern_entrance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Аварийный процесс пишет tick до остановки у eastern_entrance."""
    code = main(["--config", str(APP_YAML), "--fail-lidar-after", "eastern_entrance"])
    assert code == 1
    records = _records(capsys.readouterr().err)
    reached = [
        item["waypoint_id"] for item in records if item["message"] == "waypoint reached"
    ]
    assert reached == ["eastern_entrance"]
    assert any(item["message"] == "lidar" for item in records)
    terminal = next(item for item in records if item["message"] == "task terminal")
    assert terminal["status"] == "FAILED"
    _assert_route_ticks(records)


def _assert_route_ticks(records: list[dict[str, object]]) -> None:
    """Проверяет, что строки tick восстанавливают маршрут раз в секунду симуляции."""
    ticks = [item for item in records if item["message"] == "tick"]
    assert len(ticks) >= 2
    required = {
        "time",
        "simulation_time",
        "task_id",
        "command_id",
        "route_index",
        "x",
        "y",
        "theta",
        "linear",
        "angular",
        "motion_state",
        "safety_reason",
        "lidar_status",
    }
    assert required <= set(ticks[0])
    times = [_number(item["simulation_time"]) for item in ticks]
    gaps = [later - earlier for earlier, later in itertools.pairwise(times)]
    assert times[0] >= 0
    assert all(gap > 0 for gap in gaps)
    assert max(gaps) <= 1.05
    assert any(gap >= 0.95 for gap in gaps)


def _number(value: object) -> float:
    """Достаёт число времени из поля журнала."""
    assert isinstance(value, int | float)
    assert not isinstance(value, bool)
    return float(value)
