from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Self
from uuid import UUID

from chromadb import Collection as NativeCollection
from chromadb.api.collection_configuration import UpdateCollectionConfiguration
from chromadb.api.types import (
    URI,
    CollectionMetadata,
    DataLoader,
    DeleteResult,
    Document,
    Embeddable,
    Embedding,
    EmbeddingFunction,
    Image,
    Include,
    Loadable,
    OneOrMany,
    PyEmbedding,
    ReadLevel,
    Where,
    WhereDocument,
)

from ._internal.batch import pack
from ._internal.decl import CollectionDecl
from ._internal.ingest import (
    IngestError,
    IngestReport,
    batches,
    bounded_size,
    validate_size,
)
from ._internal.results import align, groups, rows
from ._records import Hit, Record

if TYPE_CHECKING:
    from ._client import Chroma


class Collection(CollectionDecl):
    """Use native Chroma operations without manually aligning record columns."""

    def __init__(
        self, native: NativeCollection, *, batch_limit: Callable[[], int] | None = None
    ) -> None:
        self.native = native
        self._batch_limit = batch_limit

    @classmethod
    def open(
        cls,
        store: Chroma,
        /,
        *,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> Self:
        native = store.native.get_collection(
            cls.declared_name(),
            embedding_function=embedding_function,
            data_loader=data_loader,
        )
        return cls(native, batch_limit=store.get_max_batch_size)

    @property
    def id(self) -> UUID:
        return self.native.id

    @property
    def name(self) -> str:
        return self.native.name

    @property
    def metadata(self) -> CollectionMetadata | None:
        return self.native.metadata

    def modify(
        self,
        *,
        name: str | None = None,
        metadata: CollectionMetadata | None = None,
        configuration: UpdateCollectionConfiguration | None = None,
    ) -> None:
        self.native.modify(name=name, metadata=metadata, configuration=configuration)

    def add(self, records: Record | Sequence[Record], /) -> None:
        columns = pack(records)
        self.native.add(**columns)

    def update(self, records: Record | Sequence[Record], /) -> None:
        columns = pack(records)
        self.native.update(**columns)

    def upsert(self, records: Record | Sequence[Record], /) -> None:
        columns = pack(records)
        self.native.upsert(**columns)

    def ingest(
        self, records: Iterable[Record], /, *, batch_size: int | None = None
    ) -> IngestReport:
        """Upsert a stream in bounded batches without retrying failures."""
        validate_size(batch_size)
        maximum = self._batch_limit() if self._batch_limit is not None else None
        size = bounded_size(batch_size, maximum)
        written = completed = 0
        current: list[Record] | None = None
        try:
            for batch in batches(records, size):
                current = batch
                self.upsert(batch)
                written += len(batch)
                completed += 1
                current = None
                del batch
        except Exception as error:
            report = IngestReport(written, completed)
            ids = (
                tuple(record.id for record in current) if current is not None else None
            )
            raise IngestError(report, ids) from error
        return IngestReport(written, completed)

    def get(
        self,
        ids: OneOrMany[str] | None = None,
        *,
        where: Where | None = None,
        where_document: WhereDocument | None = None,
        limit: int | None = None,
        offset: int | None = None,
        include: Include | None = None,
    ) -> list[Record]:
        fields: Include = ["metadatas", "documents"] if include is None else include
        result = self.native.get(
            ids=ids,
            where=where,
            where_document=where_document,
            limit=limit,
            offset=offset,
            include=fields,
        )
        return rows(result)

    def peek(self, limit: int = 10) -> list[Record]:
        result = self.native.peek(limit=limit)
        return rows(result)

    def get_many(
        self, ids: Sequence[str], /, *, include: Include | None = None
    ) -> list[Record | None]:
        """Keep the input order, repeated IDs and missing positions."""
        if not ids:
            return []
        records = self.get(list(dict.fromkeys(ids)), include=include)
        return align(ids, records)

    def count(self, *, read_level: ReadLevel = ReadLevel.INDEX_AND_WAL) -> int:
        return self.native.count(read_level=read_level)

    def query(
        self,
        *,
        query_embeddings: OneOrMany[Embedding] | OneOrMany[PyEmbedding] | None = None,
        query_texts: OneOrMany[Document] | None = None,
        query_images: OneOrMany[Image] | None = None,
        query_uris: OneOrMany[URI] | None = None,
        ids: OneOrMany[str] | None = None,
        n_results: int = 10,
        where: Where | None = None,
        where_document: WhereDocument | None = None,
        include: Include | None = None,
    ) -> list[list[Hit]]:
        fields: Include = (
            ["metadatas", "documents", "distances"] if include is None else include
        )
        result = self.native.query(
            query_embeddings=query_embeddings,
            query_texts=query_texts,
            query_images=query_images,
            query_uris=query_uris,
            ids=ids,
            n_results=n_results,
            where=where,
            where_document=where_document,
            include=fields,
        )
        return groups(result)

    def delete(
        self,
        ids: list[str] | None = None,
        *,
        where: Where | None = None,
        where_document: WhereDocument | None = None,
        limit: int | None = None,
    ) -> DeleteResult:
        return self.native.delete(
            ids=ids, where=where, where_document=where_document, limit=limit
        )
