from collections.abc import Sequence
from typing import cast

from chromadb.api.types import Embedding, GetResult, PyEmbedding, QueryResult

from .._records import Hit, Record


def align(ids: Sequence[str], records: Sequence[Record], /) -> list[Record | None]:
    indexed = {record.id: record for record in records}
    return [indexed.get(id_) for id_ in ids]


def rows(result: GetResult) -> list[Record]:
    embeddings = result["embeddings"]
    documents = result["documents"]
    metadatas = result["metadatas"]
    uris = result["uris"]
    data = result["data"]
    return [
        Record(
            id=id_,
            embedding=cast(Embedding | PyEmbedding, embeddings[i])
            if embeddings is not None
            else None,
            document=documents[i] if documents is not None else None,
            metadata=metadatas[i] if metadatas is not None else None,
            uri=uris[i] if uris is not None else None,
            image=data[i] if data is not None else None,
        )
        for i, id_ in enumerate(result["ids"])
    ]


def groups(result: QueryResult) -> list[list[Hit]]:
    embeddings = result["embeddings"]
    documents = result["documents"]
    metadatas = result["metadatas"]
    uris = result["uris"]
    distances = result["distances"]
    data = result["data"]
    batches: list[list[Hit]] = []
    for i, ids in enumerate(result["ids"]):
        group: GetResult = {
            "ids": ids,
            "embeddings": embeddings[i] if embeddings is not None else None,
            "documents": documents[i] if documents is not None else None,
            "metadatas": metadatas[i] if metadatas is not None else None,
            "uris": uris[i] if uris is not None else None,
            "data": data[i] if data is not None else None,
            "included": result["included"],
        }
        batch = rows(group)
        ranked = distances[i] if distances is not None else None
        batches.append(
            [
                Hit(record, ranked[j] if ranked is not None else None)
                for j, record in enumerate(batch)
            ]
        )
    return batches
