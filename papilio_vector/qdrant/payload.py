"""Typed Qdrant payload indexes and native conditions."""

from dataclasses import dataclass
from typing import ClassVar

from qdrant_client.http import models

from ._filters import match


@dataclass(frozen=True, slots=True)
class _Field:
    name: str
    index: ClassVar[models.PayloadSchemaType]


class Keyword(_Field):
    __slots__ = ()

    index = models.PayloadSchemaType.KEYWORD

    def eq(self, value: str, /) -> models.FieldCondition:
        return match(self.name, value)


class Bool(_Field):
    __slots__ = ()

    index = models.PayloadSchemaType.BOOL

    def eq(self, value: bool, /) -> models.FieldCondition:
        return match(self.name, value)


class Int(_Field):
    __slots__ = ()

    index = models.PayloadSchemaType.INTEGER

    def eq(self, value: int, /) -> models.FieldCondition:
        return match(self.name, value)

    def range(
        self,
        *,
        gt: int | None = None,
        gte: int | None = None,
        lt: int | None = None,
        lte: int | None = None,
    ) -> models.FieldCondition:
        bounds = models.Range(gt=gt, gte=gte, lt=lt, lte=lte)
        return models.FieldCondition(key=self.name, range=bounds)


class Float(_Field):
    __slots__ = ()

    index = models.PayloadSchemaType.FLOAT

    def range(
        self,
        *,
        gt: float | None = None,
        gte: float | None = None,
        lt: float | None = None,
        lte: float | None = None,
    ) -> models.FieldCondition:
        bounds = models.Range(gt=gt, gte=gte, lt=lt, lte=lte)
        return models.FieldCondition(key=self.name, range=bounds)
