"""Единое тело ошибки REST и код запроса."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any
from uuid import UUID, uuid4

from robot_platform.domain.errors import DomainError, InferenceUnavailable, PlanRejected
from robot_platform.safety.guard import SafetyError

_request_id: ContextVar[str | None] = ContextVar(
    "robot_platform_request_id", default=None
)


class ApiError(Exception):
    """Ошибка маршрута с уже выбранными кодом HTTP и кодом тела."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Запоминает статус и поля error."""
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details or {}


def bind_request_id(header: str | None) -> str:
    """Берёт UUID из заголовка или создаёт новый и кладёт его в контекст."""
    request_id = header if header is not None and _is_uuid(header) else str(uuid4())
    _request_id.set(request_id)
    return request_id


def current_request_id() -> str:
    """Возвращает идентификатор текущего запроса."""
    value = _request_id.get()
    if value is None:
        value = str(uuid4())
        _request_id.set(value)
    return value


def error_body(
    code: str, message: str, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Собирает тело ошибки из ТЗ."""
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": current_request_id(),
            "details": details or {},
        }
    }


def from_domain(exc: DomainError) -> ApiError:
    """Переводит ошибку предметной модели в статус HTTP."""
    text = str(exc)
    if text == "TASK_CONFLICT":
        return ApiError(409, "TASK_CONFLICT", "Другая задача движения уже идёт.")
    if text == "TASK_ACTIVE":
        return ApiError(409, "TASK_ACTIVE", "Сброс мира при активной задаче запрещён.")
    if text == "NOT_PAUSED":
        return ApiError(
            409, "NOT_PAUSED", "Подтверждение движения доступно только на паузе."
        )
    if text == "CONFIRM_REFUSED":
        return ApiError(
            409,
            "CONFIRM_REFUSED",
            "Подтвердить можно только текущую выполняемую задачу.",
        )
    if text == "MOTION_LATCHED":
        return ApiError(
            409,
            "MOTION_LATCHED",
            "Аварийная блокировка не даёт начать движение.",
        )
    if isinstance(exc, PlanRejected):
        return ApiError(400, "BAD_REQUEST", str(exc))
    if isinstance(exc, InferenceUnavailable):
        return ApiError(503, "PLANNER_UNAVAILABLE", str(exc))
    if isinstance(exc, SafetyError):
        status = 409 if "скорость" in text or "корпус" in text else 503
        return ApiError(status, "RESET_REFUSED", text)
    return ApiError(400, "BAD_REQUEST", text)


def _is_uuid(value: str) -> bool:
    """Проверяет, что строка заголовка является UUID."""
    try:
        UUID(value)
    except ValueError:
        return False
    return True
