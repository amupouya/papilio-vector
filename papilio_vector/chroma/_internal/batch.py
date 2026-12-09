from collections.abc import Sequence
from typing import TypedDict, TypeVar, cast

from chromadb.api.types import (
    URI,
    Document,
    Embedding,
    Image,
    Metadata,
    PyEmbedding,
    normalize_embeddings,
)
from numpy import ndarray

from .._records import Record

T = TypeVar("T")


class Columns(TypedDict):
    ids: list[str]
    embeddings: list[Embedding] | list[PyEmbedding] | None
    documents: list[Document] | None
    metadatas: list[Metadata] | None
    uris: list[URI] | None
    images: list[Image] | None


def _present(values: list[T | None]) -> list[T] | None:
    # Chroma's annotations omit nullable entries supported in these columns.
    return cast(list[T], values) if any(value is not None for value in values) else None


def _array(vector: PyEmbedding) -> Embedding:
    values = vector if isinstance(vector, list) else list(vector)
    normalized = normalize_embeddings(values)
    assert normalized is not None
    return normalized[0]


def _vectors(
    values: list[Embedding | PyEmbedding],
) -> list[Embedding] | list[PyEmbedding] | None:
    if not values:
        return None
    if all(isinstance(vector, list) for vector in values):
        return cast(list[PyEmbedding], values)
    if all(isinstance(vector, ndarray) for vector in values):
        return cast(list[Embedding], values)
    # Chroma chooses its batch format from the first vector. Preserve row order
    # and keep existing arrays unchanged when the input uses different formats.
    return [
        vector if isinstance(vector, ndarray) else _array(vector) for vector in values
    ]


def pack(records: Record | Sequence[Record]) -> Columns:
    batch = [records] if isinstance(records, Record) else records
    ids: list[str] = []
    embeddings: list[Embedding | PyEmbedding] = []
    documents: list[Document | None] = []
    metadatas: list[Metadata | None] = []
    uris: list[URI | None] = []
    images: list[Image] = []
    for record in batch:
        ids.append(record.id)
        if record.embedding is not None:
            embeddings.append(record.embedding)
        if record.image is not None:
            images.append(record.image)
        documents.append(record.document)
        metadatas.append(record.metadata)
        uris.append(record.uri)
    if embeddings and len(embeddings) != len(ids):
        raise ValueError("A Chroma write batch must supply all embeddings or none")
    if images and len(images) != len(ids):
        raise ValueError("A Chroma write batch must supply all images or none")
    return Columns(
        ids=ids,
        embeddings=_vectors(embeddings),
        documents=_present(documents),
        metadatas=_present(metadatas),
        uris=_present(uris),
        images=images or None,
    )
