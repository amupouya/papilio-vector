# Chroma

Use `Chroma.memory()`, `Chroma.from_path(path)`, or `Chroma.from_url(url)`
to create a synchronous client. The store closes clients it creates when
leaving its context. `Chroma(client)` still borrows an existing client.
The adapters convert records to native write columns and results back to rows.

Install from PyPI with `python -m pip install 'papilio-vector[chroma]'`.
Save the example as `chroma_example.py` and run `python chroma_example.py`:

```python
from papilio_vector.chroma import Chroma, Collection, Hit, Record


def find_published(docs: Collection, vector: list[float]) -> list[Hit]:
    (hits,) = docs.query(
        query_embeddings=vector,
        where={"status": "published"},
        n_results=1,
    )
    return hits


with Chroma.memory() as store:
    docs = store.get_or_create_collection("guides")
    docs.upsert(
        [
            Record("install", [1.0, 0.0], "Installation", {"status": "published"}),
            Record(
                "rewrite", (0.0, 1.0), "New installation guide", {"status": "draft"}
            ),
        ]
    )
    hits = find_published(docs, [0.0, 1.0])
    print(hits[0].record.id)
```

The example prints `install`. The draft has the closest vector but does not
match the metadata filter. In an application, create the client at startup
and pass the matching collection to each feature, as `find_published()` does.
Give Chroma an `embedding_function` when it should embed documents or queries.

## Async HTTP

With the Chroma extra installed, start a temporary server in one terminal:

```sh
chroma run --host 127.0.0.1 --port 8000 --path ./chroma-demo
```

Save this example as `chroma_async_example.py` and run it with
`python chroma_async_example.py`. It prints `install`.

```python
from asyncio import run

from papilio_vector.chroma import AsyncChroma, AsyncCollection, Hit, Record


async def find_published(docs: AsyncCollection, vector: list[float]) -> list[Hit]:
    (hits,) = await docs.query(
        query_embeddings=vector,
        where={"status": "published"},
        n_results=1,
    )
    return hits


async def main() -> None:
    store = await AsyncChroma.from_url("http://127.0.0.1:8000")
    docs = await store.get_or_create_collection("guides")
    await docs.upsert(
        Record("install", [1.0, 0.0], "Installation", {"status": "published"})
    )
    hits = await find_published(docs, [1.0, 0.0])
    print(hits[0].record.id)


run(main())
```

In a service, call `AsyncChroma.from_url()` at startup and reuse the store
on that event loop. The async Chroma SDK client has no public close operation
in 1.5.9, so Papilio does not call private shutdown hooks. Use the same
`Record` and `Hit` types as in the sync path.

## Operations

| Area | Methods |
| --- | --- |
| Collections | `create_collection`, `get_collection`, `get_collection_by_id`, `get_or_create_collection`, `list_collections`, `count_collections`, `delete_collection`, and `Collection.modify` |
| Writes | `add`, `update`, and `upsert` each accept one `Record` or a sequence of records |
| Streaming writes | `ingest` consumes records in bounded native upserts and reports confirmed progress |
| Reads | `get` by ID or native filter, `get(limit=..., offset=...)`, `peek`, and `count` |
| Searches | `query` accepts native embedding, text, image, or URI arguments and returns a group of ordered `Hit` objects per input query |
| Deletes | `delete` with IDs or native filters returns the native deleted count |

Use `where` and `where_document` with Chroma's native filter syntax. Request
result fields with `include`. An omitted field is `None`; embeddings are not
returned by default. `Hit.distance` is Chroma's distance, not a normalized
score. An empty match list is kept in its original query position.

One wrapper write is one native batch. Use `store.get_max_batch_size()` when
preparing larger writes. A batch supplies either all explicit embeddings or
none. Python lists, tuples, and NumPy arrays can appear in the same record
batch. Native errors, including dimension mismatch, reach the caller unwrapped.

Use `store.native` and `collection.native` for capabilities without a row
adapter. `query()` on local Chroma supports dense retrieval with native
metadata and document filters. It does not provide ranked sparse retrieval
or hybrid fusion. For a self-hosted dense and sparse search, see
[Qdrant hybrid search](qdrant.md#named-vectors-and-hybrid-search).

The integration suite uses a disposable persistent database and a local
Chroma server over HTTP.

## Stream a large import

Use `ingest()` when the input is bigger than one batch or comes from an
iterator. It pulls at most one batch from the input before each native
upsert. The store uses Chroma's batch limit. An optional `batch_size` sets
a smaller batch size and is capped at the backend limit.

Save as `chroma_ingest.py` and run `python chroma_ingest.py`. It prints `9 3`.

```python
from collections.abc import Iterator

from papilio_vector.chroma import Chroma, Record


def input_records() -> Iterator[Record]:
    for row in range(9):
        yield Record(f"guide-{row}", embedding=[1.0, 0.0])


with Chroma.memory() as store:
    guides = store.create_collection("imported-guides")
    report = guides.ingest(input_records(), batch_size=4)
    print(report.written, report.batches)
```

For `AsyncCollection`, `await guides.ingest(records)` accepts either a regular
or asynchronous iterable. Use an asynchronous source for asynchronous I/O.
The report counts records and batches acknowledged by Chroma, not unique IDs
or changes to the collection's size.

When reading the source or writing a batch fails, `IngestError.report`
shows the acknowledged prefix. `batch_ids` lists the unconfirmed batch's
IDs, or is `None` when reading failed before a batch was submitted.
The original error is available as `__cause__`. Papilio does not retry or
roll back earlier writes. An unconfirmed write can have reached the server,
so reconcile those IDs before deciding how to resume. Async cancellation
propagates unchanged.

If you wrapped a native collection directly with `Collection(native)` or
`AsyncCollection(native)`, the wrapper has no client-level batch limit.
Pass a `batch_size` supported by your server in that case.
