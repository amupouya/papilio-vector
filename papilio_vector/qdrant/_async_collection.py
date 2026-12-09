from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Self

from qdrant_client import AsyncQdrantClient
from qdrant_client.conversions import common_types as types
from qdrant_client.http import models

from ._internal.query import QueryInput, hybrid_plan

if TYPE_CHECKING:
    from ._async_client import AsyncQdrant


class AsyncCollection:
    """Await native Qdrant operations with a bound collection name."""

    collection_name: ClassVar[str] = ""

    def __init__(self, client: AsyncQdrantClient, name: str) -> None:
        self._client = client
        self._name = name

    @classmethod
    def bind(cls, store: AsyncQdrant, /) -> Self:
        if not cls.collection_name:
            raise ValueError(f"Set collection_name on {cls.__name__} first")
        return cls(store.native, cls.collection_name)

    @property
    def name(self) -> str:
        return self._name

    async def upsert(
        self,
        points: types.Points,
        /,
        *,
        wait: bool = True,
        ordering: types.WriteOrdering | None = None,
        shard_key_selector: types.ShardKeySelector | None = None,
        update_filter: types.Filter | None = None,
        update_mode: types.UpdateMode | None = None,
        timeout: int | None = None,
    ) -> types.UpdateResult:
        return await self._client.upsert(
            collection_name=self._name,
            points=points,
            wait=wait,
            ordering=ordering,
            shard_key_selector=shard_key_selector,
            update_filter=update_filter,
            update_mode=update_mode,
            timeout=timeout,
        )

    async def query(
        self,
        query: QueryInput | None = None,
        *,
        using: str | None = None,
        prefetch: types.Prefetch | list[types.Prefetch] | None = None,
        query_filter: types.Filter | None = None,
        search_params: types.SearchParams | None = None,
        limit: int = 10,
        offset: int | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        lookup_from: types.LookupLocation | None = None,
        consistency: types.ReadConsistency | None = None,
        shard_key_selector: types.ShardKeySelector | None = None,
        timeout: int | None = None,
    ) -> types.QueryResponse:
        return await self._client.query_points(
            collection_name=self._name,
            query=query,
            using=using,
            prefetch=prefetch,
            query_filter=query_filter,
            search_params=search_params,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            lookup_from=lookup_from,
            consistency=consistency,
            shard_key_selector=shard_key_selector,
            timeout=timeout,
        )

    async def query_groups(
        self,
        group_by: str,
        query: QueryInput | None = None,
        *,
        using: str | None = None,
        prefetch: types.Prefetch | list[types.Prefetch] | None = None,
        query_filter: types.Filter | None = None,
        search_params: types.SearchParams | None = None,
        limit: int = 10,
        group_size: int = 3,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        score_threshold: float | None = None,
        with_lookup: types.WithLookupInterface | None = None,
        lookup_from: types.LookupLocation | None = None,
        consistency: types.ReadConsistency | None = None,
        shard_key_selector: types.ShardKeySelector | None = None,
        timeout: int | None = None,
    ) -> types.GroupsResult:
        return await self._client.query_points_groups(
            self.name,
            group_by,
            query=query,
            using=using,
            prefetch=prefetch,
            query_filter=query_filter,
            search_params=search_params,
            limit=limit,
            group_size=group_size,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            with_lookup=with_lookup,
            lookup_from=lookup_from,
            consistency=consistency,
            shard_key_selector=shard_key_selector,
            timeout=timeout,
        )

    async def hybrid(
        self,
        dense: list[float],
        sparse: types.SparseVector,
        *,
        dense_name: str = "dense",
        sparse_name: str = "sparse",
        query_filter: types.Filter | None = None,
        limit: int = 10,
        offset: int | None = None,
        candidates: int | None = None,
        rrf: models.Rrf | None = None,
        with_payload: types.WithPayloadInterface = True,
        with_vectors: types.WithVector = False,
        timeout: int | None = None,
    ) -> types.QueryResponse:
        """Fuse two named vector searches with native Qdrant RRF in one query."""
        fusion, prefetch = hybrid_plan(
            dense,
            sparse,
            dense_name=dense_name,
            sparse_name=sparse_name,
            window=limit + (offset or 0),
            candidates=candidates,
            rrf=rrf,
        )
        return await self.query(
            query=fusion,
            prefetch=prefetch,
            query_filter=query_filter,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            timeout=timeout,
        )
