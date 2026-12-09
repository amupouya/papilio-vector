# Qdrant

Install the independently selectable Qdrant extra from this checkout:

```sh
python -m pip install '.[qdrant]'
```

Use `Qdrant.from_url(url)`, `Qdrant.memory()`, or `Qdrant.from_path(path)`
to create a client and close it with a context manager. `Qdrant(client)`
borrows an existing client. Create or migrate collections separately, then
bind each collection's name once when wiring its feature. Binding does not
create the collection or send a request.

Save this example as `qdrant_example.py` and run `python qdrant_example.py`.
It prints `1 0.5`. The draft has a higher similarity score but does not
match the payload filter.

```python
from papilio_vector.qdrant import (
    Collection,
    Distance,
    Filter,
    Point,
    Qdrant,
    QueryResponse,
    VectorParams,
    match,
)


def find_active(products: Collection, vector: list[float]) -> QueryResponse:
    active = Filter(must=match("status", "active"))
    return products.query(query=vector, query_filter=active, limit=1)


with Qdrant.memory() as store:
    vectors = VectorParams(size=2, distance=Distance.DOT)
    store.native.create_collection("products", vectors_config=vectors)
    products = store.collection("products")
    products.upsert(
        [
            Point(id=1, vector=[0.5, 0.5], payload={"status": "active"}),
            Point(id=2, vector=[1.0, 0.0], payload={"status": "draft"}),
        ]
    )
    (product,) = find_active(products, [1.0, 0.0]).points
    print(product.id, product.score)
```

Use `Qdrant.from_url("http://127.0.0.1:6333")` to connect to a server
instead of the in-process client. Pass the bound `Collection` to the
feature, as `find_active()` does, so it only receives the collection it
uses. Other features can use the same client with different collections.

`Point` is the native `PointStruct`. `upsert()` returns the native
`UpdateResult` and sends one batch. `query()` uses the SDK's `query_points()`
and returns its `QueryResponse` without converting point IDs, scores, or
payloads. Use `store.native` for operations beyond this adapter, such as
collection setup and payload index management. Additional Qdrant model
types remain available as `papilio_vector.qdrant.models`.

## Named vectors and hybrid search

Store multiple vectors on the same point by their native names. Use
`query(..., using="dense")` to search just one of them, or `hybrid()` to
search a dense and a sparse vector and fuse their rankings in one request.

Save this example as `qdrant_hybrid.py` and run `python qdrant_hybrid.py`.
It prints `1`. The draft is a closer match on both branches but is filtered
out before ranking.

```python
from papilio_vector.qdrant import (
    Distance,
    Filter,
    Point,
    Qdrant,
    SparseVector,
    SparseVectorParams,
    VectorParams,
    match,
)

with Qdrant.memory() as store:
    vectors = {"dense": VectorParams(size=2, distance=Distance.DOT)}
    sparse_vectors = {"sparse": SparseVectorParams()}
    store.native.create_collection(
        "products", vectors_config=vectors, sparse_vectors_config=sparse_vectors
    )
    products = store.collection("products")
    products.upsert(
        [
            Point(
                id=1,
                vector={
                    "dense": [0.5, 0.5],
                    "sparse": SparseVector(indices=[3], values=[0.5]),
                },
                payload={"status": "active"},
            ),
            Point(
                id=2,
                vector={
                    "dense": [1.0, 0.0],
                    "sparse": SparseVector(indices=[3], values=[1.0]),
                },
                payload={"status": "draft"},
            ),
        ]
    )
    active = Filter(must=match("status", "active"))
    terms = SparseVector(indices=[3], values=[1.0])
    result = products.hybrid([1.0, 0.0], terms, query_filter=active, limit=1)
    print(result.points[0].id)
```

`match()` only builds a native `FieldCondition`; combine it with other
conditions on the same `Filter`. On a server, create a native keyword
payload index on `status` if the collection regularly filters on it.

Change `dense_name` and `sparse_name` when the collection uses other names.
Set `candidates` to control how many points each branch prefetches. It
defaults to the larger of 50 and `limit + offset`; an explicit smaller
value than the requested window raises `ValueError`. Pass `models.Rrf`
as `rrf` to tune Qdrant's ranking. For another fusion strategy, more than
two branches, or separate filters per branch, pass native `Prefetch` and
query models to `query()`.

## Native async

Use `AsyncQdrant.from_url(url)` for HTTP or gRPC, or `AsyncQdrant.memory()`
and `AsyncQdrant.from_path(path)` for the local SDK. Enter the store with
`async with` to close clients it owns.
`AsyncQdrant(client)` borrows an existing native async client and never closes
it. Binding an `AsyncCollection` still does not send a request.

Save as `qdrant_async.py` and run `python qdrant_async.py`. It prints `1`.

```python
from asyncio import run

from papilio_vector import qdrant as q


class Guides(q.AsyncCollection):
    collection_name = "guides"
    text = q.vectors.Dense("text", size=2, distance=q.Distance.COSINE)


async def main() -> None:
    async with q.AsyncQdrant.memory() as store:
        change = await q.collections.plan_async(store, Guides)
        await q.collections.apply_async(store, change)
        guides = Guides.bind(store)
        point = q.Point(id=1, vector={Guides.text.name: [1.0, 0.0]})
        await guides.upsert([point])
        result = await guides.query([1.0, 0.0], using=Guides.text.name, limit=1)
        print(result.points[0].id)


run(main())
```

`upsert()`, `query()`, `query_groups()` and `hybrid()` await native SDK
operations and return the same SDK result types as the sync adapter.
For deployment, `plan_async()`, `apply_async()` and `switch_alias_async()`
are explicit operations. Payload indexes still require server Qdrant.

Use `await upsert()` for batches on the async path. The Qdrant SDK's
`upload_points()` is synchronous even on `AsyncQdrantClient`, so the async
collection does not expose a blocking `upload()` or run it in a thread.
