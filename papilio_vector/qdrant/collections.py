"""Explicit Qdrant provisioning, payload indexes, and alias rollout."""

from dataclasses import dataclass
from inspect import getmembers_static
from typing import Literal, TypeAlias

from qdrant_client.http import models

from .._internal.compare import differences
from ._async_client import AsyncQdrant
from ._async_collection import AsyncCollection
from ._client import Qdrant
from ._collection import Collection
from .payload import Bool, Float, Int, Keyword
from .vectors import Dense, Sparse

CollectionType: TypeAlias = type[Collection] | type[AsyncCollection]
_Settings: TypeAlias = tuple[
    dict[str, models.VectorParams],
    dict[str, models.SparseVectorParams],
    dict[str, models.PayloadSchemaType],
]


@dataclass(frozen=True, slots=True)
class Plan:
    name: str
    status: Literal["missing", "unchanged", "additive", "conflict"]
    collection: CollectionType
    add_indexes: tuple[str, ...] = ()
    differences: tuple[str, ...] = ()


def _settings(collection: CollectionType) -> _Settings:
    dense: dict[str, models.VectorParams] = {}
    sparse: dict[str, models.SparseVectorParams] = {}
    fields: dict[str, models.PayloadSchemaType] = {}
    for _, value in getmembers_static(collection):
        if isinstance(value, (Dense, Sparse)):
            if value.name in dense or value.name in sparse:
                raise ValueError(f"Duplicate Qdrant vector name {value.name!r}")
            if isinstance(value, Dense):
                dense[value.name] = value.config
            else:
                sparse[value.name] = value.config
        elif isinstance(value, (Keyword, Int, Float, Bool)):
            if value.name in fields:
                raise ValueError(f"Duplicate Qdrant payload field {value.name!r}")
            fields[value.name] = value.index
    return dense, sparse, fields


def _target(collection: CollectionType, target: str | None) -> str:
    name = collection.collection_name if target is None else target
    if not name:
        raise ValueError(f"Set collection_name on {collection.__name__} first")
    return name


def _require_concrete(name: str, aliases: models.CollectionsAliasesResponse) -> None:
    if any(entry.alias_name == name for entry in aliases.aliases):
        raise ValueError(
            f"Plan changes against a concrete collection, not alias {name!r}"
        )


def _review(
    name: str,
    collection: CollectionType,
    settings: _Settings,
    current: models.CollectionInfo | None,
) -> Plan:
    dense, sparse, fields = settings
    if current is None:
        return Plan(name, "missing", collection, tuple(fields))
    params = current.config.params
    live_dense = params.vectors if isinstance(params.vectors, dict) else {}
    live_sparse = params.sparse_vectors or {}
    changed = differences(
        {key: value.model_dump(exclude_none=True) for key, value in dense.items()},
        {key: value.model_dump() for key, value in live_dense.items()},
        prefix="vectors",
    ) + differences(
        {key: value.model_dump(exclude_none=True) for key, value in sparse.items()},
        {key: value.model_dump() for key, value in live_sparse.items()},
        prefix="sparse_vectors",
    )
    indexes = current.payload_schema
    additions = tuple(key for key in fields if key not in indexes)
    changed += tuple(
        f"payload.{key}"
        for key in fields
        if key in indexes and indexes[key].data_type != fields[key]
    )
    status = "conflict" if changed else "additive" if additions else "unchanged"
    return Plan(name, status, collection, additions, changed)


def _plan(
    store: Qdrant, name: str, collection: CollectionType, settings: _Settings
) -> Plan:
    aliases = store.native.get_aliases()
    _require_concrete(name, aliases)
    current = (
        store.native.get_collection(name)
        if store.native.collection_exists(name)
        else None
    )
    return _review(name, collection, settings, current)


async def _plan_async(
    store: AsyncQdrant, name: str, collection: CollectionType, settings: _Settings
) -> Plan:
    aliases = await store.native.get_aliases()
    _require_concrete(name, aliases)
    exists = await store.native.collection_exists(name)
    current = await store.native.get_collection(name) if exists else None
    return _review(name, collection, settings, current)


def plan(
    store: Qdrant, collection: CollectionType, /, *, target: str | None = None
) -> Plan:
    name = _target(collection, target)
    return _plan(store, name, collection, _settings(collection))


async def plan_async(
    store: AsyncQdrant, collection: CollectionType, /, *, target: str | None = None
) -> Plan:
    name = _target(collection, target)
    return await _plan_async(store, name, collection, _settings(collection))


def _require_compatible(change: Plan) -> None:
    if change.status == "conflict":
        raise ValueError(f"Qdrant collection {change.name!r} has incompatible settings")


def apply(store: Qdrant, change: Plan, /) -> None:
    settings = _settings(change.collection)
    current = _plan(store, change.name, change.collection, settings)
    _require_compatible(current)
    if current.status == "unchanged":
        return
    dense, sparse, fields = settings
    if current.status == "missing":
        store.native.create_collection(
            current.name, vectors_config=dense, sparse_vectors_config=sparse or None
        )
    for key in current.add_indexes:
        store.native.create_payload_index(current.name, key, field_schema=fields[key])


async def apply_async(store: AsyncQdrant, change: Plan, /) -> None:
    settings = _settings(change.collection)
    current = await _plan_async(store, change.name, change.collection, settings)
    _require_compatible(current)
    if current.status == "unchanged":
        return
    dense, sparse, fields = settings
    if current.status == "missing":
        await store.native.create_collection(
            current.name, vectors_config=dense, sparse_vectors_config=sparse or None
        )
    for key in current.add_indexes:
        await store.native.create_payload_index(
            current.name, key, field_schema=fields[key]
        )


def _alias_changes(
    existing: models.CollectionsAliasesResponse, alias: str, to: str
) -> list[models.AliasOperations]:
    if any(entry.alias_name == to for entry in existing.aliases):
        raise ValueError(f"Alias destination {to!r} must be a concrete collection")
    operations: list[models.AliasOperations] = []
    for entry in existing.aliases:
        if entry.alias_name == alias:
            if entry.collection_name == to:
                return []
            operations.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=alias)
                )
            )
            break
    operations.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=to, alias_name=alias)
        )
    )
    return operations


def switch_alias(store: Qdrant, alias: str, /, *, to: str) -> bool:
    """Change the live alias in one native operation, leaving both collections."""
    existing = store.native.get_aliases()
    operations = _alias_changes(existing, alias, to)
    return not operations or store.native.update_collection_aliases(operations)


async def switch_alias_async(store: AsyncQdrant, alias: str, /, *, to: str) -> bool:
    existing = await store.native.get_aliases()
    operations = _alias_changes(existing, alias, to)
    return not operations or await store.native.update_collection_aliases(operations)
