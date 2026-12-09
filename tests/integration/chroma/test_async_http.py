from asyncio import run
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from shutil import which
from socket import socket
from subprocess import STDOUT, Popen, TimeoutExpired
from sys import executable
from time import monotonic, sleep
from urllib.request import urlopen

import pytest

try:
    from chromadb import AsyncHttpClient
    from chromadb.config import Settings
    from chromadb.errors import InvalidArgumentError
    from numpy import asarray, float32
except ModuleNotFoundError as error:
    if error.name != "chromadb":
        raise
    pytest.skip("Install the Chroma extra", allow_module_level=True)

from papilio_vector.chroma import (
    AsyncChroma,
    AsyncCollection,
    Chroma,
    IngestError,
    Record,
    collections,
    meta,
)


@pytest.fixture
def chroma_port(tmp_path: Path) -> Iterator[int]:
    cli = which("chroma", path=str(Path(executable).parent))
    assert cli is not None, "Install the full Chroma extra to run the HTTP test"
    host = "127.0.0.1"
    with socket() as listener:
        listener.bind((host, 0))
        port = int(listener.getsockname()[1])

    heartbeat = f"http://{host}:{port}/api/v2/heartbeat"
    with (tmp_path / "server.log").open("w+") as log:
        server = Popen(
            [cli, "run", "--host", host, "--port", str(port), "--path", str(tmp_path)],
            stdout=log,
            stderr=STDOUT,
        )
        try:
            until = monotonic() + 10
            while server.poll() is None and monotonic() < until:
                try:
                    with urlopen(heartbeat, timeout=0.25):
                        break
                except OSError:
                    sleep(0.05)
            else:
                log.seek(0)
                pytest.fail(f"Chroma server did not start:\n{log.read()}")
            yield port
        finally:
            server.terminate()
            try:
                server.wait(timeout=3)
            except TimeoutExpired:
                server.kill()
                server.wait()


async def _check_async_contract(port: int) -> None:
    settings = Settings(anonymized_telemetry=False)
    client = await AsyncHttpClient(host="127.0.0.1", port=port, settings=settings)
    store = AsyncChroma(client)
    assert store.native is client
    assert await store.heartbeat() > 0
    assert await store.get_max_batch_size() > 1

    docs = await store.create_collection("guides", metadata={"revision": 1})
    orders = await store.get_or_create_collection("orders")
    assert await store.count_collections() == 2
    found = await store.list_collections()
    assert {item.name for item in found} == {"guides", "orders"}
    await docs.modify(name="published-guides", metadata={"revision": 2})

    class Guides(AsyncCollection):
        collection_name = "published-guides"

    reopened = await Guides.open(store)
    assert isinstance(reopened, Guides)
    assert reopened.id == docs.id
    assert reopened.metadata == {"revision": 2}
    by_id = await store.get_collection_by_id(docs.id)
    assert by_id.name == reopened.name

    first = Record("install", asarray([1.0, 0.0], dtype=float32), "Install guide")
    second = Record("rewrite", (0.0, 1.0), metadata={"status": "draft"})
    await docs.upsert([first, second])
    await docs.update(Record("install", metadata={"status": "published"}))
    await orders.add(Record("install", [0.0, 1.0]))
    assert await docs.count() == 2
    (guide,) = await docs.get("install")
    assert guide.document == "Install guide"
    assert guide.metadata == {"status": "published"}
    assert guide.embedding is None
    assert await docs.get("missing") == []
    assert await docs.get_many(["install", "absent", "install"]) == [guide, None, guide]
    assert len(await docs.peek(1)) == 1

    hits = await docs.query(query_embeddings=[[1.0, 0.0], [0.0, 1.0]], n_results=1)
    assert [group[0].record.id for group in hits] == ["install", "rewrite"]
    assert hits[0][0].distance == 0.0
    (published,) = await docs.query(
        query_embeddings=[0.0, 1.0], where={"status": "published"}, n_results=1
    )
    assert published[0].record.id == "install"
    with pytest.raises(InvalidArgumentError, match="dimension"):
        await docs.upsert(Record("wrong-size", [1.0, 0.0, 0.0]))

    deleted = await docs.delete(where={"status": "draft"})
    assert deleted["deleted"] == 1
    await store.delete_collection("published-guides")
    assert await orders.count() == 1


def test_async_collections_and_records_over_http(chroma_port: int) -> None:
    run(_check_async_contract(chroma_port))


def test_owned_sync_http_connects_to_url(chroma_port: int) -> None:
    with Chroma.from_url(f"http://127.0.0.1:{chroma_port}") as store:
        assert store.heartbeat() > 0


def test_async_ingest_streams_to_http(chroma_port: int) -> None:
    async def verify() -> None:
        store = await AsyncChroma.from_url(f"http://127.0.0.1:{chroma_port}")
        created = await store.create_collection("async-import")

        class Imports(AsyncCollection):
            collection_name = "async-import"

        docs = await Imports.open(store)
        assert docs.id == created.id

        async def records() -> AsyncIterator[Record]:
            yield Record("one", [1.0, 0.0])
            yield Record("two", [1.0, 0.0])
            assert await docs.count() == 2
            yield Record("three", [0.0, 1.0])

        report = await docs.ingest(records(), batch_size=2)
        assert (report.written, report.batches) == (3, 2)

        empty = await docs.ingest(iter(()))
        assert (empty.written, empty.batches) == (0, 0)
        assert await docs.count() == 3

        invalid = iter([Record("four", [1.0, 0.0]), Record("bad", [1.0, 0.0, 0.0])])
        with pytest.raises(IngestError) as failed:
            await docs.ingest(invalid, batch_size=1)
        assert failed.value.report.written == 1
        assert failed.value.batch_ids == ("bad",)
        assert isinstance(failed.value.__cause__, InvalidArgumentError)
        assert await docs.count() == 4

    run(verify())


def test_dishka_binds_each_async_collection_once(chroma_port: int) -> None:
    pytest.importorskip("dishka")
    from dishka import make_async_container

    from papilio_vector.chroma.dishka import AsyncCollectionProvider

    class Guides(AsyncCollection):
        collection_name = "guides-di"
        status = meta.Str("status")

    class Support(AsyncCollection):
        collection_name = "support-di"

    async def verify() -> None:
        store = await AsyncChroma.from_url(f"http://127.0.0.1:{chroma_port}")
        guides_plan = await collections.plan_async(store, Guides)
        assert guides_plan.status == "missing"
        await collections.apply_async(store, guides_plan)
        support_plan = await collections.plan_async(store, Support)
        await collections.apply_async(store, support_plan)
        provider = AsyncCollectionProvider(store, Guides, Support)
        async with make_async_container(provider) as container:
            guides = await container.get(Guides)
            support = await container.get(Support)
            assert isinstance(guides, Guides)
            assert isinstance(support, Support)
            assert guides is await container.get(Guides)
            assert guides.id != support.id
            await guides.upsert(
                Record("start", [1.0, 0.0], metadata={"status": "active"})
            )
            found = await guides.get(where=Guides.status.eq("active"))
            assert [record.id for record in found] == ["start"]
        assert await store.count_collections() == 2

    run(verify())
