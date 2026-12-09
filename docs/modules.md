# Modular collections

Define the collection class in its feature module. Importing it does not
open a connection or create anything. Provision collections at deployment,
then open or bind them at startup. Pass the resulting instance to the module
as an ordinary typed dependency.

## Chroma

Install with `python -m pip install 'papilio-vector[chroma]'`. Save this example as
`chroma_module.py` and run `python chroma_module.py`. It prints `install`.

```python
from papilio_vector import chroma as ch


class Guides(ch.Collection):
    collection_name = "guides"
    index_schema = ch.collections.hnsw(space="cosine")
    status = ch.meta.Str("status")
    year = ch.meta.Int("year")


def find_recent(guides: Guides, vector: list[float]) -> list[ch.Hit]:
    criteria = ch.meta.all_(Guides.status.eq("published"), Guides.year.gte(2025))
    (hits,) = guides.query(query_embeddings=vector, where=criteria, n_results=1)
    return hits


with ch.Chroma.memory() as store:
    # Deployment
    change = ch.collections.plan(store, Guides)
    ch.collections.apply(store, change)

    # Application startup and feature use
    guides = Guides.open(store)
    guide = ch.Record(
        "install", [1.0, 0.0], metadata={"status": "published", "year": 2026}
    )
    guides.upsert(guide)
    hits = find_recent(guides, [1.0, 0.0])
    print(hits[0].record.id)
```

The field declarations configure indexes and filter operands. They do not
require existing records to contain the fields. Set `index_schema` to any
compatible native `Schema` to configure the index yourself. `plan()` reports
missing, unchanged, or conflicting declarations. `apply()` creates only a
missing collection. For async HTTP, subclass `AsyncCollection` and use
`plan_async()`, `apply_async()` and `await Guides.open(store)`.

`get_many()` preserves input order, repeated IDs and missing positions.
It does not replace the ordinary native `get()` behavior.

## Qdrant

Install with `python -m pip install 'papilio-vector[qdrant]'` and start a [disposable
Qdrant server](https://qdrant.tech/documentation/quickstart/). Payload index
deployment requires server Qdrant. Save this example as `qdrant_module.py`
and run it against that server. It prints `guide-a`.

```python
from papilio_vector import qdrant as q


class Guides(q.Collection):
    collection_name = "guides-live"
    semantic = q.vectors.Dense("semantic", size=2, distance=q.Distance.COSINE)
    source = q.payload.Keyword("source_id")
    status = q.payload.Keyword("status")


with q.Qdrant.from_url("http://127.0.0.1:6333") as store:
    change = q.collections.plan(store, Guides, target="guides-v1")
    q.collections.apply(store, change)
    staged = store.collection("guides-v1")
    point = q.Point(
        id=1,
        vector={Guides.semantic.name: [1.0, 0.0]},
        payload={"source_id": "guide-a", "status": "published"},
    )
    staged.upload(iter([point]), wait=True)
    q.collections.switch_alias(store, Guides.collection_name, to=staged.name)

    guides = Guides.bind(store)
    published = q.Filter(must=Guides.status.eq("published"))
    result = guides.query_groups(
        Guides.source.name,
        query=[1.0, 0.0],
        using=Guides.semantic.name,
        query_filter=published,
        group_size=1,
    )
    print(result.groups[0].id)
```

Plan against a concrete collection, not a live alias. `apply()` creates a
missing collection or adds missing payload indexes. It reports incompatible
settings without rewriting the existing collection. The alias switch is
atomic on the server, but it does not coordinate writes during backfill or
provide compare-and-swap between deployers. `upload()` is Qdrant's native
lazy uploader and does not return per-point receipts.

## Optional Dishka

Install `'papilio-vector[chroma,dishka]'` or `'papilio-vector[qdrant,dishka]'`. Pass the existing store
and module classes to the backend's provider. It registers each collection
under its own type at `Scope.APP` and borrows the client. Closing the container
does not close the client.

```python
from dishka import make_async_container
from papilio_vector.chroma.dishka import AsyncCollectionProvider

provider = AsyncCollectionProvider(store, Guides, Support)
async with make_async_container(provider) as container:
    guides = await container.get(Guides)
    support = await container.get(Support)
```

Here `Guides` and `Support` subclass Chroma's `AsyncCollection`. For
synchronous collections use the backend's `CollectionProvider` with
`make_container`. The same classes work without any DI container. To select
many classes at startup, use Papilio Tools `discovery.classes()` on chosen
modules and pass the result to the provider. No discovery runs on imports.

For async Qdrant, subclass `qdrant.AsyncCollection` and use
`papilio_vector.qdrant.dishka.AsyncCollectionProvider` with a store obtained
from `AsyncQdrant.from_url()`. The provider binds the name without network
I/O. The store, not the container, closes the client it created.
