from typing import TypedDict

from qdrant_client.conversions import common_types as types


class ReadOptions(TypedDict, total=False):
    with_payload: types.WithPayloadInterface
    with_vectors: types.WithVector
    consistency: types.ReadConsistency | None
    shard_key_selector: types.ShardKeySelector | None
    timeout: int | None


class WriteOptions(TypedDict, total=False):
    wait: bool
    ordering: types.WriteOrdering | None
    shard_key_selector: types.ShardKeySelector | None
    timeout: int | None
