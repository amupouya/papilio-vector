from asyncio import run
from os import getenv
from pathlib import Path
from uuid import uuid4

import pytest

try:
    from qdrant_client import AsyncQdrantClient
except ModuleNotFoundError as error:
    if error.name != "qdrant_client":
        raise
    pytest.skip("Install the Qdrant extra", allow_module_level=True)

from papilio_vector import qdrant as q


def test_async_module_deploy_search_and_switch_alias() -> None:
    url = getenv("PAPILIO_TEST_QDRANT_URL")
    if not url:
        pytest.skip("Set PAPILIO_TEST_QDRANT_URL to a disposable Qdrant server")
    suffix = uuid4().hex

    class Guides(q.AsyncCollection):
        collection_name = f"async_guides_live_{suffix}"
        text = q.vectors.Dense("text", size=2, distance=q.Distance.DOT)
        terms = q.vectors.Sparse("terms")
        source = q.payload.Keyword("source_id")
        status = q.payload.Keyword("status")

    async def verify() -> None:
        first, second = f"async_guides_v1_{suffix}", f"async_guides_v2_{suffix}"
        async with q.AsyncQdrant.from_url(url) as store:
            live = Guides.bind(store)
            assert isinstance(store.native, AsyncQdrantClient)
            assert not await store.native.collection_exists(live.name)
            created: list[str] = []
            try:
                for target in (first, second):
                    initial = await q.collections.plan_async(
                        store, Guides, target=target
                    )
                    assert initial.status == "missing"
                    created.append(target)
                    await q.collections.apply_async(store, initial)
                    ready = await q.collections.plan_async(store, Guides, target=target)
                    assert ready.status == "unchanged"

                old = store.collection(first)
                points = [
                    q.Point(
                        id=id_,
                        vector={
                            Guides.text.name: [score, 0.0],
                            Guides.terms.name: q.SparseVector(
                                indices=[3], values=[score]
                            ),
                        },
                        payload={"source_id": source, "status": status},
                    )
                    for id_, score, source, status in [
                        (1, 0.9, "guide-a", "active"),
                        (2, 0.8, "guide-a", "active"),
                        (3, 0.7, "guide-b", "active"),
                        (4, 1.0, "draft", "inactive"),
                    ]
                ]
                result = await old.upsert(points)
                assert result.status == q.models.UpdateStatus.COMPLETED
                assert await q.collections.switch_alias_async(
                    store, live.name, to=first
                )

                active = q.Filter(must=Guides.status.eq("active"))
                groups = await live.query_groups(
                    Guides.source.name,
                    query=[1.0, 0.0],
                    using=Guides.text.name,
                    query_filter=active,
                    group_size=1,
                    limit=2,
                )
                assert [(group.id, group.hits[0].id) for group in groups.groups] == [
                    ("guide-a", 1),
                    ("guide-b", 3),
                ]

                terms = q.SparseVector(indices=[3], values=[1.0])
                fused = await live.hybrid(
                    [1.0, 0.0],
                    terms,
                    dense_name=Guides.text.name,
                    sparse_name=Guides.terms.name,
                    query_filter=active,
                    limit=1,
                )
                assert isinstance(fused, q.QueryResponse)
                assert [hit.id for hit in fused.points] == [1]

                staged = store.collection(second)
                await staged.upsert(
                    [q.Point(id=5, vector={Guides.text.name: [1.0, 0.0]})]
                )
                assert await q.collections.switch_alias_async(
                    store, live.name, to=second
                )
                after = await live.query([1.0, 0.0], using=Guides.text.name, limit=1)
                assert [hit.id for hit in after.points] == [5]
                assert await store.native.collection_exists(first)
            finally:
                for target in created:
                    await store.native.delete_collection(target)

    run(verify())


def test_owned_async_qdrant_releases_its_storage_lock(tmp_path: Path) -> None:
    async def verify() -> None:
        vectors_config = q.VectorParams(size=2, distance=q.Distance.DOT)
        async with q.AsyncQdrant.from_path(tmp_path) as store:
            await store.native.create_collection(
                "guides", vectors_config=vectors_config
            )
            async with q.AsyncQdrant(store.native) as borrowed:
                assert await borrowed.native.collection_exists("guides")
            assert await store.native.collection_exists("guides")
        async with q.AsyncQdrant.from_path(tmp_path) as reopened:
            assert await reopened.native.collection_exists("guides")

    run(verify())


def test_async_dishka_binds_concrete_types_without_owning_the_client() -> None:
    pytest.importorskip("dishka")
    from dishka import make_async_container

    from papilio_vector.qdrant.dishka import AsyncCollectionProvider

    class Guides(q.AsyncCollection):
        collection_name = "guides"

    class Support(q.AsyncCollection):
        collection_name = "support"

    async def verify() -> None:
        async with q.AsyncQdrant.memory() as store:
            provider = AsyncCollectionProvider(store, Guides, Support)
            async with make_async_container(provider) as container:
                guides = await container.get(Guides)
                support = await container.get(Support)
                assert isinstance(guides, Guides)
                assert isinstance(support, Support)
                assert guides is await container.get(Guides)
                assert guides.name != support.name
            assert not await store.native.collection_exists(guides.name)

    run(verify())
