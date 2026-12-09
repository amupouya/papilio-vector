"""Typed Chroma metadata fields for native indexing and filters."""

from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

from chromadb import (
    BoolInvertedIndexConfig,
    FloatInvertedIndexConfig,
    IntInvertedIndexConfig,
    StringInvertedIndexConfig,
)
from chromadb.api.types import IndexConfig, Where
from chromadb.base_types import LiteralValue

_T = TypeVar("_T", bound=LiteralValue)
_N = TypeVar("_N", int, float)


@dataclass(frozen=True, slots=True)
class _Field(Generic[_T]):
    name: str
    index: ClassVar[type[IndexConfig]]

    def eq(self, value: _T, /) -> Where:
        return {self.name: {"$eq": value}}

    def ne(self, value: _T, /) -> Where:
        return {self.name: {"$ne": value}}


class _Number(_Field[_N]):
    __slots__ = ()

    def gt(self, value: _N, /) -> Where:
        return {self.name: {"$gt": value}}

    def gte(self, value: _N, /) -> Where:
        return {self.name: {"$gte": value}}

    def lt(self, value: _N, /) -> Where:
        return {self.name: {"$lt": value}}

    def lte(self, value: _N, /) -> Where:
        return {self.name: {"$lte": value}}


class Str(_Field[str]):
    __slots__ = ()

    index = StringInvertedIndexConfig


class Int(_Number[int]):
    __slots__ = ()

    index = IntInvertedIndexConfig


class Float(_Number[float]):
    __slots__ = ()

    index = FloatInvertedIndexConfig


class Bool(_Field[bool]):
    __slots__ = ()

    index = BoolInvertedIndexConfig


def all_(first: Where, second: Where, /, *rest: Where) -> Where:
    return {"$and": [first, second, *rest]}


def any_(first: Where, second: Where, /, *rest: Where) -> Where:
    return {"$or": [first, second, *rest]}
