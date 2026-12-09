from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

try:
    from chromadb import PersistentClient
    from chromadb.api.client import Client
    from chromadb.config import Settings
    from chromadb.errors import DuplicateIDError, InvalidArgumentError
    from numpy import asarray, float32
except ModuleNotFoundError as error:
    if error.name != "chromadb":
        raise
    pytest.skip("Install the Chroma extra", allow_module_level=True)

from papilio_vector.chroma import (
    Chroma,
    Collection,
    IngestError,
    Record,
    collections,
    meta,
)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Chroma]:
    settings = Settings(anonymized_telemetry=False)
    client = cast(Client, PersistentClient(path=str(tmp_path), settings=settings))
    try:
        yield Chroma(client)
    finally:
        client.close()


def test_collection_lifecycle(store: Chroma) -> None:
    assert store.heartbeat() > 0
    assert store.get_max_batch_size() > 0
    docs = store.create_collection("docs", metadata={"revision": 1})
    assert docs.metadata == {"revision": 1}
    assert store.get_or_create_collection("docs").id == docs.id
    assert store.get_collection_by_id(docs.id).name == "docs"
    assert store.count_collections() == 1
    assert [collection.name for collection in store.list_collections(limit=1)] == [
        "docs"
    ]

    docs.modify(name="docs-v2", metadata={"revision": 2})
    reopened = store.get_collection("docs-v2")
    assert reopened.id == docs.id
    assert reopened.metadata == {"revision": 2}
    store.delete_collection("docs-v2")
    assert store.list_collections() == []


def test_batch_writes_and_grouped_queries(store: Chroma) -> None:
    docs = store.create_collection("docs")
    first = Record("first", [1.0, 0.0], "install guide", {"active": False}, "urn:first")
    second = Record("second", [0.0, 1.0])
    docs.add((first, second))
    docs.update(Record("first", metadata={"active": True}))
    docs.upsert([Record("first", [1.0, 0.0], "install instructions")])

    (row,) = docs.get("first")
    assert row.document == "install instructions"
    assert row.metadata == {"active": True}
    assert row.embedding is None
    assert {row.id: row.uri for row in docs.get(include=["uris"])} == {
        "first": "urn:first",
        "second": None,
    }
    assert len(docs.get(limit=1, offset=1)) == 1
    assert docs.peek(limit=1)[0].embedding is not None
    assert docs.get("absent") == []

    nearby = docs.query(query_embeddings=[[1.0, 0.0], [0.0, 1.0]], n_results=1)
    assert [[hit.record.id for hit in group] for group in nearby] == [
        ["first"],
        ["second"],
    ]
    assert nearby[0][0].distance == 0.0
    assert nearby[1][0].record.document is None
    assert nearby[1][0].record.metadata is None

    filtered = docs.query(
        query_embeddings=[[1.0, 0.0]],
        where={"active": True},
        where_document={"$contains": "install"},
        include=[],
    )
    assert filtered[0][0].record.id == "first"
    assert filtered[0][0].distance is None
    assert docs.query(query_embeddings=[1.0, 0.0], where={"active": False}) == [[]]
    assert docs.delete(where={"active": True})["deleted"] == 1
    assert docs.delete(ids=["second"])["deleted"] == 1
    assert docs.count() == 0


def test_bad_batch_does_not_shift_embeddings_or_hide_native_errors(
    store: Chroma,
) -> None:
    docs = store.create_collection("docs")
    docs.add(Record("first", [0.0, 1.0]))
    duplicate = Record("duplicate", [1.0, 0.0])
    with pytest.raises(DuplicateIDError):
        docs.add([duplicate, duplicate])
    with pytest.raises(ValueError, match="all embeddings or none"):
        docs.upsert([Record("second"), Record("third", [1.0, 0.0])])
    with pytest.raises(InvalidArgumentError, match="dimension"):
        docs.upsert(Record("bad", [1.0, 0.0, 0.0]))
    assert docs.count() == 1


def test_batch_accepts_vectors_from_different_sources(store: Chroma) -> None:
    docs = store.create_collection("imported-guides")
    vector = asarray([1.0, 0.0, 0.0], dtype=float32)
    docs.upsert(
        [
            Record("numpy", vector, metadata={"status": "published"}),
            Record("tuple", (0.0, 1.0, 0.0), metadata={"status": "published"}),
            Record("list", [0.0, 0.0, 1.0], metadata={"status": "draft"}),
        ]
    )
    batch = docs.query(
        query_embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        n_results=1,
    )
    assert [group[0].record.id for group in batch] == ["numpy", "tuple", "list"]

    (published,) = docs.query(
        query_embeddings=[0.0, 0.0, 1.0],
        where={"status": "published"},
        n_results=3,
    )
    assert {hit.record.id for hit in published} == {"numpy", "tuple"}


def test_module_collection_applies_schema_without_hiding_drift(store: Chroma) -> None:
    class Guides(Collection):
        collection_name = "module-guides"
        index_schema = collections.hnsw(space="cosine")
        status = meta.Str("status")
        year = meta.Int("year")

    class ChangedGuides(Guides):
        index_schema = collections.hnsw(space="l2")

    initial = collections.plan(store, Guides)
    assert initial.status == "missing"
    assert store.count_collections() == 0
    collections.apply(store, initial)
    assert collections.plan(store, Guides).status == "unchanged"

    docs = Guides.open(store)
    docs.upsert(
        [
            Record("older", [1.0, 0.0], metadata={"status": "published", "year": 2024}),
            Record(
                "latest", [0.0, 1.0], metadata={"status": "published", "year": 2026}
            ),
        ]
    )
    where = meta.all_(Guides.status.eq("published"), Guides.year.gte(2025))
    (latest,) = docs.get(where=where)
    assert latest.id == "latest"
    assert docs.get_many(["latest", "missing", "latest"]) == [latest, None, latest]

    incompatible = collections.plan(store, ChangedGuides)
    assert incompatible.status == "conflict"
    assert any(path.endswith("space") for path in incompatible.differences)
    with pytest.raises(ValueError, match="incompatible"):
        collections.apply(store, incompatible)
    assert docs.count() == 2


def test_owned_persistent_store_reopens_and_borrowed_store_stays_open(
    tmp_path: Path,
) -> None:
    with Chroma.from_path(tmp_path) as store:
        docs = store.create_collection("stored-guides")
        docs.upsert(Record("guide", [1.0, 0.0]))
        with Chroma(store.native) as borrowed:
            assert borrowed.heartbeat() > 0
        assert docs.count() == 1

    with Chroma.from_path(tmp_path) as reopened:
        assert reopened.get_collection("stored-guides").count() == 1


def test_ingest_caps_the_batch_and_does_not_read_ahead(store: Chroma) -> None:
    docs = store.create_collection("streamed-guides")
    maximum = store.get_max_batch_size()

    def records() -> Iterator[Record]:
        for i in range(maximum + 1):
            if i == maximum:
                assert docs.count() == maximum
            yield Record(str(i), [1.0, 0.0])

    report = docs.ingest(records(), batch_size=maximum + 10)
    assert (report.written, report.batches) == (maximum + 1, 2)
    assert docs.count() == maximum + 1


def test_ingest_keeps_the_native_error_and_confirmed_progress(store: Chroma) -> None:
    docs = store.create_collection("partial-import")

    def records() -> Iterator[Record]:
        yield Record("first", [1.0, 0.0])
        yield Record("bad", [1.0, 0.0, 0.0])
        pytest.fail("Ingest pulled the next record after the failed write")

    with pytest.raises(IngestError) as failed:
        docs.ingest(records(), batch_size=1)
    assert failed.value.report.written == 1
    assert failed.value.report.batches == 1
    assert failed.value.batch_ids == ("bad",)
    assert isinstance(failed.value.__cause__, InvalidArgumentError)
    assert docs.count() == 1

    def interrupted() -> Iterator[Record]:
        yield Record("second", [0.0, 1.0])
        raise OSError("source closed")

    with pytest.raises(IngestError) as failed_source:
        docs.ingest(interrupted(), batch_size=1)
    assert failed_source.value.report.written == 1
    assert failed_source.value.batch_ids is None
    assert isinstance(failed_source.value.__cause__, OSError)
    assert docs.count() == 2
