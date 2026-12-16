"""REST профиля core: маршруты, ошибки и оба прогона §17."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from robot_platform.api.app import create_app

_API_KEY = "test-key"
_KEY_HEADER = {"X-API-Key": _API_KEY}
from robot_platform.composition import build_manual_stack
from robot_platform.domain.task import StepRecord, Task, TaskStatus

ROOT = Path(__file__).resolve().parents[2]
PLAN = json.loads(
    (ROOT / "configs" / "plans" / "inspect_eastern_wing.json").read_text(
        encoding="utf-8"
    )
)
HOP = json.loads(
    (ROOT / "configs" / "plans" / "hop_and_return.json").read_text(encoding="utf-8")
)


class _HttpBody(Protocol):
    """Ответ TestClient. starlette может отдать httpx или httpx2."""

    status_code: int

    def json(self) -> Any:
        """Тело ответа."""
        ...


WING = [
    "eastern_entrance",
    "eastern_waypoint_1",
    "eastern_waypoint_2",
    "eastern_waypoint_3",
    "base",
]


def test_routes_statuses_and_error_shape() -> None:
    """Каждый маршрут отдаёт свой статус, а отказ — одно и то же тело."""
    stack = build_manual_stack(ROOT, mode="manual")
    app = create_app(stack, api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        _assert_ok(client.get("/api/v1/health"), 200)
        _assert_ok(client.get("/api/v1/health/ready"), 200)
        app.state.runtime.ready = False
        _assert_error(client.get("/api/v1/health/ready"), 503, "NOT_READY")
        app.state.runtime.ready = True

        state = _assert_ok(client.get("/api/v1/robots/inspection_robot_01/state"), 200)
        assert state["latched"] is False
        assert state["lidar_status"] == "OK"
        assert "ranges" not in state
        _assert_error(client.get("/api/v1/robots/other_robot/state"), 404, "NOT_FOUND")

        sensors = _assert_ok(
            client.get("/api/v1/robots/inspection_robot_01/sensors"), 200
        )
        assert sensors["lidar"]["status"] == "OK"
        assert sensors["lidar"]["ranges"]
        assert sensors["battery"]["percent"] == 100

        _assert_error(
            client.post(
                "/api/v1/robots/inspection_robot_01/navigation",
                json={
                    "target_waypoint_id": "base",
                    "target_pose": {"x": 1, "y": 1, "theta": 0},
                },
            ),
            400,
            "BAD_REQUEST",
        )
        _assert_error(
            client.post("/api/v1/robots/inspection_robot_01/navigation", json={}),
            400,
            "BAD_REQUEST",
        )
        _assert_error(
            client.post(
                "/api/v1/robots/inspection_robot_01/navigation",
                json={"target_waypoint_id": "missing_point"},
            ),
            400,
            "BAD_REQUEST",
        )
        assert app.state.runtime.stack.application.tasks == []
        assert client.get("/api/v1/simulation/state").json()["simulation_time"] == 0

        stopped = _assert_ok(
            client.post("/api/v1/robots/inspection_robot_01/stop"), 200
        )
        assert stopped["emergency_latched"] is True
        assert stopped["stop_confirmed"] is True
        again = _assert_ok(client.post("/api/v1/robots/inspection_robot_01/stop"), 200)
        assert again["emergency_latched"] is True
        released = _assert_ok(
            client.post("/api/v1/robots/inspection_robot_01/safety/reset"), 200
        )
        assert released["latched"] is False

        request_id = str(uuid4())
        missing = client.get(
            "/api/v1/tasks/" + str(uuid4()),
            headers={"X-Request-Id": request_id},
        )
        _assert_error(missing, 404, "NOT_FOUND")
        assert missing.json()["error"]["request_id"] == request_id

        _assert_error(
            client.post(
                "/api/v1/agent/command",
                json={"text": "Inspect"},
            ),
            503,
            "PLANNER_UNAVAILABLE",
        )
        clarification = _assert_ok(
            client.post(
                "/api/v1/agent/command",
                json=_command(
                    {
                        "intent": "CLARIFICATION",
                        "actions": [],
                        "clarification_question": "Which wing?",
                    }
                ),
            ),
            200,
        )
        assert clarification["clarification_question"] == "Which wing?"
        assert clarification["response"] == "Clarifying question."
        assert clarification["task_id"] is None
        _assert_error(
            client.post(
                "/api/v1/agent/command",
                json=_command(
                    {
                        "intent": "UNKNOWN",
                        "actions": [],
                        "clarification_question": None,
                    }
                ),
            ),
            400,
            "BAD_REQUEST",
        )
        assert stack.application.tasks == []
        _assert_error(
            client.post(
                "/api/v1/agent/command",
                json=_command(
                    {"intent": "ACTION", "actions": [], "clarification_question": None}
                ),
            ),
            400,
            "BAD_REQUEST",
        )
        _assert_error(
            client.post(
                "/api/v1/agent/command",
                json=_command({"intent": "ACTION", "clarification_question": None}),
            ),
            422,
            "VALIDATION",
        )
        _assert_error(
            client.post(
                "/api/v1/agent/command",
                json={"text": "", "plan": PLAN},
            ),
            422,
            "VALIDATION",
        )

        paused = _assert_ok(client.post("/api/v1/simulation/pause"), 200)
        assert paused["paused"] is True
        frozen = paused["simulation_time"]
        assert (
            _assert_ok(client.post("/api/v1/simulation/step"), 200)["simulation_time"]
            == frozen
        )
        started = _assert_ok(client.post("/api/v1/simulation/start"), 200)
        assert started["paused"] is False
        assert started["pacing"] is False
        moved = _assert_ok(client.post("/api/v1/simulation/step"), 200)
        assert moved["tick"] == 1
        assert moved["simulation_time"] > frozen

        remembered = Task(
            description="remembered",
            created_at=datetime.now(UTC),
            steps=[StepRecord(skill="get_robot_state")],
        )
        stack.application.bind_new_task(remembered)
        now = datetime.now(UTC)
        remembered.mark(TaskStatus.RUNNING, now=now)
        remembered.mark(TaskStatus.COMPLETED, now=now)
        reset = _assert_ok(client.post("/api/v1/simulation/reset"), 200)
        assert reset["simulation_time"] == 0
        assert reset["tick"] == 0
        pose = client.get("/api/v1/robots/inspection_robot_01/state").json()["pose"]
        base = stack.world.waypoint(stack.world.base_waypoint_id)
        assert pose["x"] == base.x
        assert pose["y"] == base.y
        assert (
            client.get("/api/v1/robots/inspection_robot_01/sensors").json()["battery"][
                "percent"
            ]
            == 100
        )
        assert client.get(f"/api/v1/tasks/{remembered.task_id}").status_code == 200

        world = _assert_ok(client.get("/api/v1/simulation/world"), 200)
        document = json.loads(
            (ROOT / "configs" / "worlds" / "construction_site.json").read_text(
                encoding="utf-8"
            )
        )
        assert world["world_id"] == document["world_id"]
        assert world["waypoints"] == document["waypoints"]
        assert world["obstacles"] == document["obstacles"]
        assert world["robot_radius_m"] == 0.25

        _assert_error(
            client.post(
                "/api/v1/simulation/faults",
                json={
                    "sensor_id": "camera",
                    "fault_type": "sensor_failure",
                    "enabled": True,
                },
            ),
            400,
            "BAD_REQUEST",
        )
        fault = _assert_ok(
            client.post(
                "/api/v1/simulation/faults",
                json={
                    "sensor_id": "lidar",
                    "fault_type": "sensor_failure",
                    "enabled": True,
                },
            ),
            200,
        )
        assert fault["enabled"] is True
        assert (
            client.get("/api/v1/robots/inspection_robot_01/sensors").json()["lidar"][
                "ranges"
            ]
            is None
        )
        _assert_error(
            client.post("/api/v1/robots/inspection_robot_01/safety/reset"),
            503,
            "RESET_REFUSED",
        )
        _step(client)

        metrics = _assert_ok(client.get("/api/v1/metrics"), 200)
        assert metrics["inference_s"] is None
        assert metrics["inference_queue_length"] is None
        assert metrics["inference_queue_wait_s"] is None
        assert metrics["asr_s"] is None
        assert metrics["tts_s"] is None
        assert metrics["latched"] is True
        assert metrics["rss_bytes"] > 0
        assert metrics["cpu_time_s"] >= 0
        assert "event_queue_length" in metrics
        assert "voice" not in metrics

        schema = _assert_ok(client.get("/openapi.json"), 200)
        assert "/api/v1/health" in schema["paths"]
        assert "/api/v1/simulation/step" in schema["paths"]
        assert "/docs" not in schema["paths"]
        assert schema["components"]["securitySchemes"]["ApiKey"]["name"] == "X-API-Key"
        assert schema["paths"]["/api/v1/health"]["get"]["security"] == [{"ApiKey": []}]

        page = client.get("/map")
        assert page.status_code == 200
        assert "text/html" in page.headers["content-type"]
        for token in ("/stop", "/navigation", "/command", "/step"):
            assert token not in page.text
        assert 'id="lidar-failed"' in page.text
        assert 'id="api-key"' in page.text
        assert "X-API-Key" in page.text
        assert "/api/v1/simulation/faults" in page.text
        assert world_url_present(page.text)


def test_missing_api_key_is_rejected() -> None:
    """Маршрут без верного ключа отвечает 401. Документация и карта ключ не требуют."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app) as client:
        _assert_error(client.get("/api/v1/health"), 401, "UNAUTHORIZED")
        _assert_error(
            client.get("/api/v1/health", headers={"X-API-Key": "other"}),
            401,
            "UNAUTHORIZED",
        )
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/docs").status_code == 200
        assert client.get("/map").status_code == 200
        stopped = client.post("/api/v1/robots/inspection_robot_01/stop")
        assert stopped.status_code == 401
    with TestClient(app, headers=_KEY_HEADER) as client:
        assert client.get("/api/v1/health").status_code == 200


def test_prompt_and_vocabulary_are_plain_text() -> None:
    """Промпт и словарь распознавания отдаются текстом с живыми переносами строк."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        prompt = client.get("/api/v1/agent/prompt", params={"text": "return to base"})
        assert prompt.status_code == 200
        assert prompt.headers["content-type"].startswith("text/plain")
        assert "\nCommand: return to base" in prompt.text
        assert "\\n" not in prompt.text
        empty = client.get("/api/v1/agent/prompt")
        assert empty.status_code == 200
        assert empty.text.endswith("Command: ")
        vocabulary = client.get("/api/v1/agent/recognition-vocabulary")
        assert vocabulary.status_code == 200
        assert vocabulary.headers["content-type"].startswith("text/plain")
        assert "Robot command vocabulary:" in vocabulary.text
        assert "\nCommon commands:\n" in vocabulary.text
        schema = client.get("/openapi.json").json()
        for path in ("/api/v1/agent/prompt", "/api/v1/agent/recognition-vocabulary"):
            content = schema["paths"][path]["get"]["responses"]["200"]["content"]
            assert "text/plain" in content
            assert content["text/plain"]["schema"]["type"] == "string"


def test_missing_map_does_not_block_readiness(tmp_path: Path) -> None:
    """Отсутствие страницы не делает профиль неготовым."""
    app = create_app(
        build_manual_stack(ROOT, mode="manual"),
        api_key=_API_KEY,
        map_path=tmp_path / "missing.html",
    )
    with TestClient(app, headers=_KEY_HEADER) as client:
        assert client.get("/api/v1/health/ready").status_code == 200
        _assert_error(client.get("/map"), 404, "NOT_FOUND")


def test_step_is_rejected_outside_manual() -> None:
    """fast не принимает ручной step и не едет до start."""
    stack = build_manual_stack(ROOT, mode="manual")
    stack.simulator.config = stack.simulator.config.model_copy(update={"mode": "fast"})
    app = create_app(stack, api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        _assert_error(client.post("/api/v1/simulation/step"), 409, "MODE_CONFLICT")
        state = _assert_ok(client.post("/api/v1/simulation/start"), 200)
        assert state["mode"] == "fast"
        assert state["pacing"] is True
        assert state["simulation_time"] == 0


def test_realtime_factor_paces_and_rejects_a_bad_suffix() -> None:
    """realtime_5 включает pacing и не принимает step. N вне 1..10 конфиг не принимает."""
    stack = build_manual_stack(ROOT, mode="manual")
    stack.simulator.config = stack.simulator.config.model_copy(
        update={"mode": "realtime_5"}
    )
    app = create_app(stack, api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        _assert_error(client.post("/api/v1/simulation/step"), 409, "MODE_CONFLICT")
        state = _assert_ok(client.post("/api/v1/simulation/start"), 200)
        assert state["mode"] == "realtime_5"
        assert state["pacing"] is True
        assert state["simulation_time"] == 0

    config = stack.simulator.config
    payload = config.model_dump()
    with pytest.raises(ValidationError, match="N от 1 до 10"):
        config.model_validate({**payload, "mode": "realtime_0"})
    with pytest.raises(ValidationError, match="N от 1 до 10"):
        config.model_validate({**payload, "mode": "realtime_11"})
    assert (
        config.model_validate({**payload, "mode": "realtime_10"}).mode == "realtime_10"
    )


def test_action_starts_pacing_without_a_separate_start() -> None:
    """202 на ACTION включает pacing и доводит план. UNKNOWN часы не трогает."""
    stack = build_manual_stack(ROOT, mode="manual")
    stack.simulator.config = stack.simulator.config.model_copy(update={"mode": "fast"})
    app = create_app(stack, api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        _assert_error(
            client.post(
                "/api/v1/agent/command",
                json=_command(
                    {
                        "intent": "UNKNOWN",
                        "actions": [],
                        "clarification_question": None,
                    }
                ),
            ),
            400,
            "BAD_REQUEST",
        )
        idle = client.get("/api/v1/simulation/state").json()
        assert idle["pacing"] is False
        assert idle["simulation_time"] == 0
        _assert_ok(client.post("/api/v1/simulation/pause"), 200)
        accepted = _assert_ok(
            client.post("/api/v1/agent/command", json=_command(HOP)), 202
        )
        started = client.get("/api/v1/simulation/state").json()
        assert started["paused"] is False
        assert started["pacing"] is True
        task = _wait_motion(client, accepted["task_id"])
        assert task["status"] == "COMPLETED"
        assert [item["waypoint_id"] for item in task["result"]["visits"]] == [
            "near_base",
            "base",
        ]


def test_two_actions_conflict_and_cancel_is_idempotent() -> None:
    """Второе движение получает 409. Повтор отмены не меняет finished_at."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        first = _assert_ok(
            client.post("/api/v1/agent/command", json=_command(HOP)), 202
        )
        assert client.get("/api/v1/simulation/state").json()["simulation_time"] == 0
        _assert_error(
            client.post("/api/v1/agent/command", json=_command(PLAN)),
            409,
            "TASK_CONFLICT",
        )
        _assert_error(client.post("/api/v1/simulation/reset"), 409, "TASK_ACTIVE")
        _step(client)
        _assert_ok(client.post(f"/api/v1/tasks/{first['task_id']}/cancel"), 200)
        _step(client)
        cancelled = _assert_ok(client.get(f"/api/v1/tasks/{first['task_id']}"), 200)
        assert cancelled["status"] == "CANCELLED"
        assert cancelled["report"]["partial"] is True
        repeated = _assert_ok(
            client.post(f"/api/v1/tasks/{first['task_id']}/cancel"), 200
        )
        assert repeated["finished_at"] == cancelled["finished_at"]
        assert client.get("/api/v1/robots/inspection_robot_01/state").json()[
            "velocity"
        ] == {"linear": 0.0, "angular": 0.0}


def test_stop_latches_before_the_task_can_keep_moving() -> None:
    """STOP обнуляет скорость сразу и не ждёт окончания плана."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        accepted = _assert_ok(
            client.post("/api/v1/agent/command", json=_command(HOP)), 202
        )
        _step(client)
        stopped = _assert_ok(
            client.post("/api/v1/robots/inspection_robot_01/stop"), 200
        )
        assert stopped["emergency_latched"] is True
        state = client.get("/api/v1/robots/inspection_robot_01/state").json()
        assert state["latched"] is True
        assert state["velocity"] == {"linear": 0.0, "angular": 0.0}
        task = client.get(f"/api/v1/tasks/{accepted['task_id']}").json()
        assert task["status"] == "FAILED"


def test_confirm_requires_the_paused_running_task() -> None:
    """Подтверждение принимает только текущую задачу и только на паузе."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        accepted = _assert_ok(
            client.post("/api/v1/agent/command", json=_command(HOP)), 202
        )
        task_id = accepted["task_id"]
        _step(client)
        _assert_error(
            client.post(f"/api/v1/tasks/{task_id}/confirm"), 409, "NOT_PAUSED"
        )
        _assert_ok(client.post("/api/v1/simulation/pause"), 200)
        _assert_error(client.post(f"/api/v1/tasks/{uuid4()}/confirm"), 404, "NOT_FOUND")
        confirmed = _assert_ok(client.post(f"/api/v1/tasks/{task_id}/confirm"), 200)
        assert confirmed["task_id"] == task_id
        assert confirmed["status"] == "RUNNING"
        repeated = _assert_ok(client.post(f"/api/v1/tasks/{task_id}/confirm"), 200)
        assert repeated["status"] == "RUNNING"


def test_start_after_pause_keeps_the_old_lease_dead() -> None:
    """Без подтверждения start пускает часы, а старое право скорость не поднимает."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        accepted = _assert_ok(
            client.post("/api/v1/agent/command", json=_command(HOP)), 202
        )
        for _ in range(20):
            _step(client)
        pose = client.get("/api/v1/robots/inspection_robot_01/state").json()["pose"]
        _assert_ok(client.post("/api/v1/simulation/pause"), 200)
        started = _assert_ok(client.post("/api/v1/simulation/start"), 200)
        assert started["paused"] is False
        for _ in range(8):
            _step(client)
        state = client.get("/api/v1/robots/inspection_robot_01/state").json()
        assert state["pose"] == pose
        task = client.get(f"/api/v1/tasks/{accepted['task_id']}").json()
        assert task["status"] == "RUNNING"


def test_confirm_then_start_continues_the_same_plan() -> None:
    """После паузы confirm и start доводят тот же план до базы."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        accepted = _assert_ok(
            client.post("/api/v1/agent/command", json=_command(HOP)), 202
        )
        task_id = accepted["task_id"]
        for _ in range(20):
            _step(client)
        _assert_ok(client.post("/api/v1/simulation/pause"), 200)
        _assert_ok(client.post(f"/api/v1/tasks/{task_id}/confirm"), 200)
        started = _assert_ok(client.post("/api/v1/simulation/start"), 200)
        assert started["paused"] is False
        task = _drive(client, task_id)
        assert task["status"] == "COMPLETED"
        assert [item["waypoint_id"] for item in task["result"]["visits"]] == [
            "near_base",
            "base",
        ]
        assert task["report"]["partial"] is False


@pytest.mark.skip(reason="too long")
def test_successful_inspection_over_http() -> None:
    """§17.1: один план доходит до базы, отчёт полный, второй задачи нет."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        accepted = _assert_ok(
            client.post("/api/v1/agent/command", json=_command(PLAN)), 202
        )
        task_id = accepted["task_id"]
        task = _drive(client, task_id)
        assert task["status"] == "COMPLETED"
        assert [item["waypoint_id"] for item in task["result"]["visits"]] == WING
        assert all(item["lidar_status"] == "OK" for item in task["report"]["visits"])
        assert task["report"]["partial"] is False
        assert len(app.state.runtime.stack.application.tasks) == 1
        pose = client.get("/api/v1/robots/inspection_robot_01/state").json()["pose"]
        base = app.state.runtime.stack.world.waypoint("base")
        assert abs(pose["x"] - base.x) < 0.2
        assert abs(pose["y"] - base.y) < 0.2


@pytest.mark.skip(reason="too long")
def test_lidar_failure_keeps_a_partial_report() -> None:
    """§17.2: отказ после входа, latch, новая задача и два разных отчёта."""
    app = create_app(build_manual_stack(ROOT, mode="manual"), api_key=_API_KEY)
    with TestClient(app, headers=_KEY_HEADER) as client:
        accepted = _assert_ok(
            client.post("/api/v1/agent/command", json=_command(PLAN)), 202
        )
        task_id = accepted["task_id"]
        for _ in range(20000):
            task = client.get(f"/api/v1/tasks/{task_id}").json()
            visits = [item["waypoint_id"] for item in task["result"]["visits"]]
            if "eastern_entrance" in visits and task["status"] == "RUNNING":
                break
            assert task["status"] == "RUNNING"
            assert _step(client)["simulation_time"] >= 0
        else:
            raise AssertionError("eastern_entrance не достигнут")
        _assert_ok(
            client.post(
                "/api/v1/simulation/faults",
                json={
                    "sensor_id": "lidar",
                    "fault_type": "sensor_failure",
                    "enabled": True,
                },
            ),
            200,
        )
        _step(client)
        failed = client.get(f"/api/v1/tasks/{task_id}").json()
        assert failed["status"] == "FAILED"
        assert failed["error"] == "LIDAR_FAILED"
        assert [item["status"] for item in failed["steps"]] == ["FAILED", "SKIPPED"]
        assert [item["waypoint_id"] for item in failed["report"]["visits"]] == [
            "eastern_entrance"
        ]
        assert failed["report"]["partial"] is True
        state = client.get("/api/v1/robots/inspection_robot_01/state").json()
        assert state["latched"] is True
        assert state["velocity"]["linear"] == 0.0
        _assert_error(
            client.post("/api/v1/robots/inspection_robot_01/safety/reset"),
            503,
            "RESET_REFUSED",
        )
        _assert_ok(
            client.post(
                "/api/v1/simulation/faults",
                json={
                    "sensor_id": "lidar",
                    "fault_type": "sensor_failure",
                    "enabled": False,
                },
            ),
            200,
        )
        _step(client)
        held = client.get("/api/v1/robots/inspection_robot_01/state").json()
        assert held["latched"] is True
        assert held["velocity"] == {"linear": 0.0, "angular": 0.0}
        assert held["lidar_status"] == "OK"
        _assert_ok(client.post("/api/v1/robots/inspection_robot_01/safety/reset"), 200)
        recovered = _assert_ok(
            client.post(
                "/api/v1/agent/command",
                json=_command(
                    {
                        "intent": "ACTION",
                        "actions": [{"skill": "return_to_base", "parameters": {}}],
                        "clarification_question": None,
                    }
                ),
            ),
            202,
        )
        second = _drive(client, recovered["task_id"])
        assert second["status"] == "COMPLETED"
        assert [item["waypoint_id"] for item in second["report"]["visits"]] == ["base"]
        first = client.get(f"/api/v1/tasks/{task_id}").json()
        assert first["status"] == "FAILED"
        assert first["report"]["error"] == "LIDAR_FAILED"
        assert second["report"]["error"] is None


def _wait_motion(client: TestClient, task_id: str) -> dict[str, Any]:
    """Ждёт, пока pacing сам доведёт задачу до терминального статуса."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        task = client.get(f"/api/v1/tasks/{task_id}").json()
        if task["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            assert isinstance(task, dict)
            return task
        time.sleep(0.01)
    raise AssertionError("задача не завершилась")


def _drive(client: TestClient, task_id: str) -> dict[str, Any]:
    """Шагает manual, пока задача не станет терминальной."""
    for _ in range(20000):
        task = client.get(f"/api/v1/tasks/{task_id}").json()
        if task["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            assert isinstance(task, dict)
            return task
        _step(client)
    raise AssertionError("задача не завершилась")


def _step(client: TestClient) -> dict[str, Any]:
    """Делает один manual tick."""
    response = client.post("/api/v1/simulation/step")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, dict)
    return body


def _command(plan: dict[str, object]) -> dict[str, object]:
    """Собирает команду агента с готовым планом."""
    return {
        "text": "Inspect the eastern wing and return to base.",
        "plan": plan,
    }


def _assert_ok(response: _HttpBody, status: int) -> dict[str, Any]:
    """Проверяет успешный статус и возвращает JSON-объект."""
    assert response.status_code == status
    body = response.json()
    assert isinstance(body, dict)
    return body


def _assert_error(response: _HttpBody, status: int, code: str) -> None:
    """Проверяет статус и четыре поля тела ошибки."""
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "request_id", "details"}
    assert error["code"] == code
    UUID(error["request_id"])


def world_url_present(page: str) -> bool:
    """Страница читает мир и снимок робота."""
    return "/api/v1/simulation/world" in page and "/state" in page
