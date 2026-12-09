from collections.abc import Iterator, Sequence
from typing import Unpack

from qdrant_client import QdrantClient
from qdrant_client.conversions import common_types as types

from .point_options import ReadOptions, WriteOptions


class Points:
    def __init__(self, client: QdrantClient, name: str) -> None:
        self._client = client
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def retrieve(
        self, ids: Sequence[types.PointId], /, **options: Unpack[ReadOptions]
    ) -> list[types.Record]:
        return self._client.retrieve(self.name, ids, **options)

    def scroll(
        self,
        *,
        scroll_filter: types.Filter | None = None,
        limit: int = 10,
        offset: types.PointId | None = None,
        order_by: types.OrderBy | None = None,
        **options: Unpack[ReadOptions],
    ) -> tuple[list[types.Record], types.PointId | None]:
        return self._client.scroll(
            self.name,
            scroll_filter=scroll_filter,
            limit=limit,
            offset=offset,
            order_by=order_by,
            **options,
        )

    def iter_points(
        self,
        *,
        scroll_filter: types.Filter | None = None,
        page_size: int = 100,
        offset: types.PointId | None = None,
        **options: Unpack[ReadOptions],
    ) -> Iterator[types.Record]:
        """Follow native ID cursors lazily, without taking a snapshot."""
        if page_size <= 0:
            raise ValueError("page_size must be greater than zero")
        while True:
            points, offset = self.scroll(
                scroll_filter=scroll_filter, limit=page_size, offset=offset, **options
            )
            yield from points
            if offset is None:
                break

    def set_payload(
        self,
        payload: types.Payload,
        points: types.PointsSelector,
        *,
        key: str | None = None,
        **options: Unpack[WriteOptions],
    ) -> types.UpdateResult:
        """Merge selected fields without rewriting vectors or other fields."""
        return self._client.set_payload(self.name, payload, points, key=key, **options)

    def overwrite_payload(
        self,
        payload: types.Payload,
        points: types.PointsSelector,
        **options: Unpack[WriteOptions],
    ) -> types.UpdateResult:
        """Replace the payload without rewriting vectors."""
        return self._client.overwrite_payload(self.name, payload, points, **options)

    def delete_payload(
        self,
        keys: Sequence[str],
        points: types.PointsSelector,
        **options: Unpack[WriteOptions],
    ) -> types.UpdateResult:
        return self._client.delete_payload(self.name, keys, points, **options)

    def clear_payload(
        self, points_selector: types.PointsSelector, **options: Unpack[WriteOptions]
    ) -> types.UpdateResult:
        return self._client.clear_payload(self.name, points_selector, **options)

    def delete(
        self, points_selector: types.PointsSelector, **options: Unpack[WriteOptions]
    ) -> types.UpdateResult:
        """Delete points using the required native ID or filter selector."""
        return self._client.delete(self.name, points_selector, **options)
