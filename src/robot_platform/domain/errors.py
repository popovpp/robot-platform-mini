"""Ошибки предметных правил, не связанные с разбором JSON."""


class DomainError(ValueError):
    """Нарушение инварианта предметной модели."""


class InferenceUnavailable(DomainError):
    """Очередь inference переполнена, время вышло или планировщика нет."""


class PlanRejected(DomainError):
    """Две генерации не дали исполнимый план."""
