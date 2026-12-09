from collections.abc import AsyncIterator, Sequence
from typing import Unpack

from qdrant_client import AsyncQdrantClient
from qdrant_client.conversions import common_types as types

from .point_options import ReadOptions, WriteOptions


class AsyncPoints:
    def __init__(self, client: AsyncQdrantClient, name: str) -> None:
        self._client = client
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    async def retrieve(
        self, ids: Sequence[types.PointId], /, **options: Unpack[ReadOptions]
    ) -> list[types.Record]:
        return await self._client.retrieve(self.name, ids, **options)

    async def scroll(
        self,
        *,
        scroll_filter: types.Filter | None = None,
        limit: int = 10,
        offset: types.PointId | None = None,
        order_by: types.OrderBy | None = None,
        **options: Unpack[ReadOptions],
    ) -> tuple[list[types.Record], types.PointId | None]:
        return await self._client.scroll(
            self.name,
            scroll_filter=scroll_filter,
            limit=limit,
            offset=offset,
            order_by=order_by,
            **options,
        )

    async def iter_points(
        self,
        *,
        scroll_filter: types.Filter | None = None,
        page_size: int = 100,
        offset: types.PointId | None = None,
        **options: Unpack[ReadOptions],
    ) -> AsyncIterator[types.Record]:
        """Follow native ID cursors lazily, without taking a snapshot."""
        if page_size <= 0:
            raise ValueError("page_size must be greater than zero")
        while True:
            points, offset = await self.scroll(
                scroll_filter=scroll_filter, limit=page_size, offset=offset, **options
            )
            for point in points:
                yield point
            if offset is None:
                break

    async def set_payload(
        self,
        payload: types.Payload,
        points: types.PointsSelector,
        *,
        key: str | None = None,
        **options: Unpack[WriteOptions],
    ) -> types.UpdateResult:
        """Merge selected fields without rewriting vectors or other fields."""
        return await self._client.set_payload(
            self.name, payload, points, key=key, **options
        )

    async def overwrite_payload(
        self,
        payload: types.Payload,
        points: types.PointsSelector,
        **options: Unpack[WriteOptions],
    ) -> types.UpdateResult:
        """Replace the payload without rewriting vectors."""
        return await self._client.overwrite_payload(
            self.name, payload, points, **options
        )

    async def delete_payload(
        self,
        keys: Sequence[str],
        points: types.PointsSelector,
        **options: Unpack[WriteOptions],
    ) -> types.UpdateResult:
        return await self._client.delete_payload(self.name, keys, points, **options)

    async def clear_payload(
        self, points_selector: types.PointsSelector, **options: Unpack[WriteOptions]
    ) -> types.UpdateResult:
        return await self._client.clear_payload(self.name, points_selector, **options)

    async def delete(
        self, points_selector: types.PointsSelector, **options: Unpack[WriteOptions]
    ) -> types.UpdateResult:
        """Delete points using the required native ID or filter selector."""
        return await self._client.delete(self.name, points_selector, **options)
