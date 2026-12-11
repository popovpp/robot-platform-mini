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


def test_truncated_shape_is_rejected() -> None:
    """План без обязательных полей не разбирается."""
    with pytest.raises(ValidationError):
        parse_fixed_plan({"intent": "ACTION"})
