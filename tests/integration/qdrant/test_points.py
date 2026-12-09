from asyncio import run
from os import getenv
from uuid import uuid4

import pytest

pytest.importorskip("qdrant_client")

from papilio_vector import qdrant as q


@pytest.fixture
def url() -> str:
    endpoint = getenv("PAPILIO_TEST_QDRANT_URL")
    if not endpoint:
        pytest.skip("Set PAPILIO_TEST_QDRANT_URL to a disposable Qdrant server")
    return endpoint


STATUS = q.payload.Keyword("status")


def _points() -> list[q.Point]:
    return [
        q.Point(id=i, vector=[1.0, 0.0], payload={STATUS.name: "active", "tag": "seed"})
        for i in range(5)
    ]


def test_archive_scan_and_delete_points(url: str) -> None:
    name = f"maintenance_{uuid4().hex}"
    params = q.VectorParams(size=2, distance=q.Distance.DOT)
    archived = q.Filter(must=STATUS.eq("archived"))
    with q.Qdrant.from_url(url) as store:
        assert store.native.create_collection(name, vectors_config=params)
        try:
            products = store.collection(name)
            products.upsert(_points())
            products.set_payload({STATUS.name: "archived"}, points=[0, 2, 4])
            products.overwrite_payload({"label": "updated"}, points=[1])
            products.delete_payload(["tag"], points=[3])
            (updated, cleared) = sorted(
                products.retrieve([3, 1], with_vectors=True),
                key=lambda point: int(point.id),
            )
            assert updated.payload == {"label": "updated"}
            assert cleared.payload == {STATUS.name: "active"}
            assert updated.vector == cleared.vector == [1.0, 0.0]

            first, cursor = products.scroll(scroll_filter=archived, limit=1)
            assert [point.id for point in first] == [0]
            assert cursor is not None
            scanned = list(products.iter_points(scroll_filter=archived, page_size=1))
            assert [point.id for point in scanned] == [0, 2, 4]
            assert all(
                point.payload == {STATUS.name: "archived", "tag": "seed"}
                for point in scanned
            )
            products.delete(archived)
            products.clear_payload([3])
            survivors = list(products.iter_points(page_size=1, with_vectors=True))
            assert [point.id for point in survivors] == [1, 3]
            assert survivors[1].payload == {}
            assert [point.vector for point in survivors] == [[1.0, 0.0], [1.0, 0.0]]
        finally:
            store.native.delete_collection(name)


def test_async_maintenance_keeps_vectors_and_uses_native_cursors(url: str) -> None:
    async def verify() -> None:
        name = f"async_maintenance_{uuid4().hex}"
        params = q.VectorParams(size=2, distance=q.Distance.DOT)
        archived = q.Filter(must=STATUS.eq("archived"))
        async with q.AsyncQdrant.from_url(url) as store:
            assert await store.native.create_collection(name, vectors_config=params)
            try:
                products = store.collection(name)
                await products.upsert(_points())
                await products.set_payload({STATUS.name: "archived"}, points=[0, 2, 4])
                first, cursor = await products.scroll(scroll_filter=archived, limit=1)
                assert [point.id for point in first] == [0]
                assert cursor is not None
                remaining = [
                    point.id
                    async for point in products.iter_points(
                        scroll_filter=archived, offset=cursor, page_size=1
                    )
                ]
                assert remaining == [2, 4]
                await products.delete(archived)
                await products.delete([3])
                (survivor,) = await products.retrieve([1, 2, 3], with_vectors=True)
                assert survivor.id == 1
                assert survivor.vector == [1.0, 0.0]
                assert survivor.payload == {STATUS.name: "active", "tag": "seed"}
            finally:
                await store.native.delete_collection(name)

    run(verify())
