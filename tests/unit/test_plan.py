"""Проверки валидатора фиксированного плана без движения робота."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from robot_platform.application.fixed_plan import parse_fixed_plan, validate_fixed_plan
from robot_platform.domain.errors import DomainError
from robot_platform.domain.world import World

ROOT = Path(__file__).resolve().parents[2]
WORLD = World.model_validate(
    json.loads(
        (ROOT / "configs" / "worlds" / "construction_site.json").read_text(
            encoding="utf-8"
        )
    )
)


def test_extra_field_is_rejected() -> None:
    """Лишнее поле плана не проходит разбор."""
    with pytest.raises(ValidationError):
        parse_fixed_plan(
            {
                "intent": "ACTION",
                "actions": [],
                "clarification_question": None,
                "note": "лишнее",
            }
        )


def test_stop_robot_under_action_is_rejected() -> None:
    """stop_robot допустим только с intent STOP."""
    plan = parse_fixed_plan(
        {
            "intent": "ACTION",
            "actions": [{"skill": "stop_robot", "parameters": {}}],
            "clarification_question": None,
        }
    )
    with pytest.raises(
        DomainError, match="stop_robot must be the only action in a STOP plan"
    ):
        validate_fixed_plan(plan, WORLD)


def test_unknown_skill_is_rejected() -> None:
    """Незарегистрированный skill не считается допустимым планом."""
    plan = parse_fixed_plan(
        {
            "intent": "ACTION",
            "actions": [{"skill": "fly", "parameters": {}}],
            "clarification_question": None,
        }
    )
    with pytest.raises(DomainError):
        validate_fixed_plan(plan, WORLD)


def test_initialize_accepts_only_warm_up() -> None:
    """INITIALIZE — ровно один warm_up без вопроса."""
    plan = parse_fixed_plan(
        {
            "intent": "INITIALIZE",
            "actions": [{"skill": "warm_up", "parameters": {}}],
            "clarification_question": None,
        }
    )
    validate_fixed_plan(plan, WORLD)
    empty = parse_fixed_plan(
        {"intent": "INITIALIZE", "actions": [], "clarification_question": None}
    )
    with pytest.raises(DomainError, match="INITIALIZE requires only warm_up"):
        validate_fixed_plan(empty, WORLD)


def test_truncated_shape_is_rejected() -> None:
    """План без обязательных полей не разбирается."""
    with pytest.raises(ValidationError):
        parse_fixed_plan({"intent": "ACTION"})
