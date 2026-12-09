"""Explicit deployment and drift checks for Chroma collection classes."""

from dataclasses import dataclass
from inspect import getmembers_static
from typing import Literal

from chromadb import HnswIndexConfig, Schema, VectorIndexConfig
from chromadb.api.types import Space
from chromadb.errors import NotFoundError

from .._internal.compare import differences
from ._async_client import AsyncChroma
from ._client import Chroma
from ._internal.decl import CollectionDecl
from .meta import Bool, Float, Int, Str


@dataclass(frozen=True, slots=True)
class Plan:
    name: str
    status: Literal["missing", "unchanged", "conflict"]
    schema: Schema | None
    differences: tuple[str, ...] = ()


def hnsw(*, space: Space, config: HnswIndexConfig | None = None) -> Schema:
    """Build a native vector schema that can be combined with metadata fields."""
    options = HnswIndexConfig() if config is None else config
    index = VectorIndexConfig(space=space, hnsw=options, embedding_function=None)
    return Schema().create_index(config=index)


def _schema(collection: type[CollectionDecl]) -> Schema | None:
    original = collection.index_schema
    schema = (
        Schema.deserialize_from_json(original.serialize_to_json())
        if original is not None
        else None
    )
    names: set[str] = set()
    for _, field in getmembers_static(collection):
        if not isinstance(field, (Str, Int, Float, Bool)):
            continue
        if field.name in names:
            raise ValueError(f"Duplicate Chroma metadata field {field.name!r}")
        names.add(field.name)
        if schema is None:
            schema = Schema()
        schema.create_index(config=field.index(), key=field.name)
    return schema


def _review(
    name: str, schema: Schema | None, live_schema: Schema | None, *, explicit: bool
) -> Plan:
    if schema is None:
        return Plan(name, "unchanged", None)
    if live_schema is None:
        return Plan(name, "conflict", schema, ("schema",))
    desired = schema.serialize_to_json()
    actual = live_schema.serialize_to_json()
    if not explicit:
        desired = {"keys": desired.get("keys", {})}
    changed = differences(desired, actual)
    return Plan(name, "conflict" if changed else "unchanged", schema, changed)


def plan(store: Chroma, collection: type[CollectionDecl], /) -> Plan:
    name = collection.declared_name()
    schema = _schema(collection)
    try:
        current = store.get_collection(name)
    except NotFoundError:
        return Plan(name, "missing", schema)
    return _review(
        name,
        schema,
        current.native.schema,
        explicit=collection.index_schema is not None,
    )


async def plan_async(store: AsyncChroma, collection: type[CollectionDecl], /) -> Plan:
    name = collection.declared_name()
    schema = _schema(collection)
    try:
        current = await store.get_collection(name)
    except NotFoundError:
        return Plan(name, "missing", schema)
    return _review(
        name,
        schema,
        current.native.schema,
        explicit=collection.index_schema is not None,
    )


def _needs_creation(change: Plan) -> bool:
    if change.status == "conflict":
        raise ValueError(f"Chroma collection {change.name!r} has incompatible settings")
    return change.status == "missing"


def apply(store: Chroma, change: Plan, /) -> None:
    if _needs_creation(change):
        store.create_collection(change.name, schema=change.schema)


async def apply_async(store: AsyncChroma, change: Plan, /) -> None:
    if _needs_creation(change):
        await store.create_collection(change.name, schema=change.schema)
