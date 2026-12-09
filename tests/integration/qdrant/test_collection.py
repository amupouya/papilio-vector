from collections.abc import Iterator
from contextlib import ExitStack
from os import getenv
from pathlib import Path
from uuid import uuid4

import pytest

try:
    from qdrant_client import QdrantClient
except ModuleNotFoundError as error:
    if error.name != "qdrant_client":
        raise
    pytest.skip("Install the Qdrant extra", allow_module_level=True)

from papilio_vector.qdrant import (
    Collection,
    Distance,
    Filter,
    Point,
    Qdrant,
    QueryResponse,
    SparseVector,
    SparseVectorParams,
    UpdateResult,
    VectorParams,
    collections,
    match,
    models,
    payload,
    vectors,
)


@pytest.fixture(params=["embedded", "http"])
def client(request: pytest.FixtureRequest) -> Iterator[QdrantClient]:
    if request.param == "http":
        url = getenv("PAPILIO_TEST_QDRANT_URL")
        if not url:
            pytest.skip("Set PAPILIO_TEST_QDRANT_URL to a disposable Qdrant server")
        store = Qdrant.from_url(url)
    else:
        store = Qdrant.memory()
    with store:
        yield store.native


def test_module_collection_batch_and_filtered_query(client: QdrantClient) -> None:
    suffix = uuid4().hex
    store = Qdrant(client)
    products = store.collection(f"products_{suffix}")
    orders = store.collection(f"orders_{suffix}")
    assert store.native is client
    assert not client.collection_exists(products.name)

    vectors = VectorParams(size=2, distance=Distance.DOT)
    with ExitStack() as cleanup:
        assert client.create_collection(products.name, vectors_config=vectors)
        cleanup.callback(client.delete_collection, products.name)
        assert client.create_collection(orders.name, vectors_config=vectors)
        cleanup.callback(client.delete_collection, orders.name)

        result = products.upsert(
            [
                Point(id=1, vector=[0.5, 0.5], payload={"status": "active"}),
                Point(id=2, vector=[1.0, 0.0], payload={"status": "draft"}),
            ]
        )
        assert isinstance(result, UpdateResult)
        assert result.status.value == "completed"
        orders.upsert([Point(id=1, vector=[1.0, 0.0], payload={"status": "paid"})])

        active = Filter(must=match("status", "active"))
        response = products.query(
            query=[1.0, 0.0], query_filter=active, limit=1, with_payload=["status"]
        )
        assert isinstance(response, QueryResponse)
        (point,) = response.points
        assert point.id == 1
        assert point.score == 0.5
        assert point.payload == {"status": "active"}
        assert point.vector is None
        assert orders.query(query=[1.0, 0.0], limit=1).points[0].payload == {
            "status": "paid"
        }


def test_named_vectors_and_hybrid_candidate_window(client: QdrantClient) -> None:
    store = Qdrant(client)
    products = store.collection(f"hybrid_{uuid4().hex}")
    vectors = {"image": VectorParams(size=2, distance=Distance.DOT)}
    sparse_vectors = {"terms": SparseVectorParams()}
    with ExitStack() as cleanup:
        assert client.create_collection(
            products.name, vectors_config=vectors, sparse_vectors_config=sparse_vectors
        )
        cleanup.callback(client.delete_collection, products.name)
        ranks = [
            (1.0, 1.0, "draft"),
            (0.8, 0.2, "active"),
            (0.3, 0.9, "active"),
            (0.7, 0.7, "active"),
        ]
        points = [
            Point(
                id=id_,
                vector={
                    "image": [dense, 0.0],
                    "terms": SparseVector(indices=[3], values=[sparse]),
                },
                payload={"status": status},
            )
            for id_, (dense, sparse, status) in enumerate(ranks, start=1)
        ]
        products.upsert(points)

        active = Filter(must=match("status", "active"))
        dense_query = [1.0, 0.0]
        sparse_query = SparseVector(indices=[3], values=[1.0])
        dense = products.query(dense_query, using="image", query_filter=active, limit=1)
        sparse = products.query(
            sparse_query, using="terms", query_filter=active, limit=1
        )
        assert dense.points[0].id == 2
        assert sparse.points[0].id == 3

        fused = products.hybrid(
            dense_query,
            sparse_query,
            dense_name="image",
            sparse_name="terms",
            query_filter=active,
            candidates=2,
            limit=1,
        )
        assert [(hit.id, hit.score) for hit in fused.points] == [
            (4, pytest.approx(2 / 3))
        ]

        ranking = models.Rrf(k=10, weights=[2.0, 1.0])
        page = products.hybrid(
            dense_query,
            sparse_query,
            dense_name="image",
            sparse_name="terms",
            query_filter=active,
            candidates=2,
            rrf=ranking,
            offset=1,
            limit=1,
        )
        native_plan = [
            models.Prefetch(query=dense_query, using="image", limit=2),
            models.Prefetch(query=sparse_query, using="terms", limit=2),
        ]
        fusion = models.RrfQuery(rrf=ranking)
        expected = products.query(
            fusion, prefetch=native_plan, query_filter=active, offset=1, limit=1
        )
        assert page == expected
        assert len(page.points) == 1
        with pytest.raises(ValueError, match=r"limit \+ offset"):
            products.hybrid(dense_query, sparse_query, candidates=1, limit=1, offset=1)


@pytest.mark.parametrize("client", ["http"], indirect=True)
def test_module_deployment_indexes_groups_and_alias(client: QdrantClient) -> None:
    suffix = uuid4().hex
    first, second = f"products_v1_{suffix}", f"products_v2_{suffix}"

    class Products(Collection):
        collection_name = f"products_live_{suffix}"
        picture = vectors.Dense("picture", size=2, distance=Distance.DOT)
        status = payload.Keyword("status")
        source = payload.Keyword("source_id")

    class WithYear(Products):
        year = payload.Int("year")

    class Incompatible(Products):
        picture = vectors.Dense("picture", size=3, distance=Distance.DOT)

    store = Qdrant(client)
    live = Products.bind(store)
    with ExitStack() as cleanup:
        for target in (first, second):
            initial = collections.plan(store, Products, target=target)
            assert initial.status == "missing"
            assert not client.collection_exists(target)
            cleanup.callback(client.delete_collection, target)
            collections.apply(store, initial)
            assert (
                collections.plan(store, Products, target=target).status == "unchanged"
            )

        addition = collections.plan(store, WithYear, target=first)
        assert addition.status == "additive"
        assert addition.add_indexes == ("year",)
        collections.apply(store, addition)
        assert collections.plan(store, WithYear, target=first).status == "unchanged"
        invalid = collections.plan(store, Incompatible, target=first)
        assert invalid.status == "conflict"
        assert invalid.differences == ("vectors.picture.size",)
        with pytest.raises(ValueError, match="incompatible"):
            collections.apply(store, invalid)

        old = store.collection(first)
        old.upload(
            (
                Point(
                    id=id_,
                    vector={Products.picture.name: [score, 0.0]},
                    payload={"source_id": source, "status": "active"},
                )
                for id_, score, source in [(1, 1.0, "a"), (2, 0.9, "a"), (3, 0.8, "b")]
            ),
            batch_size=2,
            wait=True,
        )
        staged = store.collection(second)
        staged.upsert([Point(id=4, vector={Products.picture.name: [1.0, 0.0]})])
        assert collections.switch_alias(store, live.name, to=first)
        active = Filter(must=Products.status.eq("active"))
        result = live.query_groups(
            Products.source.name,
            query=[1.0, 0.0],
            using=Products.picture.name,
            query_filter=active,
            limit=2,
            group_size=1,
        )
        assert [(group.id, group.hits[0].id) for group in result.groups] == [
            ("a", 1),
            ("b", 3),
        ]
        with pytest.raises(ValueError, match="concrete collection"):
            collections.plan(store, Products)
        assert collections.switch_alias(store, live.name, to=second)
        assert (
            live.query(query=[1.0, 0.0], using=Products.picture.name).points[0].id == 4
        )
        assert client.collection_exists(first)


@pytest.mark.parametrize("client", ["embedded"], indirect=True)
def test_dishka_binds_qdrant_collections_without_creating_them(
    client: QdrantClient,
) -> None:
    pytest.importorskip("dishka")
    from dishka import make_container

    from papilio_vector.qdrant.dishka import CollectionProvider

    class Products(Collection):
        collection_name = "products"

    class Orders(Collection):
        collection_name = "orders"

    store = Qdrant(client)
    provider = CollectionProvider(store, Products, Orders)
    with make_container(provider) as container:
        products = container.get(Products)
        orders = container.get(Orders)
        assert isinstance(products, Products)
        assert isinstance(orders, Orders)
        assert container.get(Products) is products
        assert products.name != orders.name
        assert not client.collection_exists(products.name)
    assert client.get_collections().collections == []


def test_owned_local_qdrant_releases_its_storage_lock(tmp_path: Path) -> None:
    vectors_config = VectorParams(size=2, distance=Distance.DOT)
    with Qdrant.from_path(tmp_path) as store:
        store.native.create_collection("records", vectors_config=vectors_config)
        with Qdrant(store.native) as borrowed:
            assert borrowed.native.collection_exists("records")
        assert store.native.collection_exists("records")
    with Qdrant.from_path(tmp_path) as reopened:
        assert reopened.native.collection_exists("records")
