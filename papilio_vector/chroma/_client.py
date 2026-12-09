from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Self
from uuid import UUID

from chromadb import EphemeralClient, HttpClient, PersistentClient
from chromadb.api import ClientAPI
from chromadb.api.client import Client
from chromadb.api.collection_configuration import CreateCollectionConfiguration
from chromadb.api.types import (
    CollectionMetadata,
    DataLoader,
    Embeddable,
    EmbeddingFunction,
    Loadable,
    Schema,
)
from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT, Settings

from ._collection import Collection


class Chroma:
    """Use a borrowed Chroma client or create one with a named constructor."""

    def __init__(self, client: ClientAPI) -> None:
        self.native = client
        self._close_owned: Callable[[], None] | None = None

    @classmethod
    def _owned(cls, native: ClientAPI, /) -> Self:
        # The SDK factories annotate ClientAPI but construct the closable Client.
        if not isinstance(native, Client):
            raise TypeError("Expected a closable Chroma client from the SDK factory")
        store = cls(native)
        store._close_owned = native.close
        return store

    @classmethod
    def from_url(
        cls,
        url: str,
        /,
        *,
        headers: dict[str, str] | None = None,
        settings: Settings | None = None,
        tenant: str = DEFAULT_TENANT,
        database: str = DEFAULT_DATABASE,
    ) -> Self:
        native = HttpClient(
            host=url,
            headers=headers,
            settings=settings,
            tenant=tenant,
            database=database,
        )
        return cls._owned(native)

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        /,
        *,
        settings: Settings | None = None,
        tenant: str = DEFAULT_TENANT,
        database: str = DEFAULT_DATABASE,
    ) -> Self:
        native = PersistentClient(
            path, settings=settings, tenant=tenant, database=database
        )
        return cls._owned(native)

    @classmethod
    def memory(
        cls,
        *,
        settings: Settings | None = None,
        tenant: str = DEFAULT_TENANT,
        database: str = DEFAULT_DATABASE,
    ) -> Self:
        native = EphemeralClient(settings=settings, tenant=tenant, database=database)
        return cls._owned(native)

    def close(self) -> None:
        closer = self._close_owned
        if closer is not None:
            self._close_owned = None
            closer()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def create_collection(
        self,
        name: str,
        *,
        schema: Schema | None = None,
        configuration: CreateCollectionConfiguration | None = None,
        metadata: CollectionMetadata | None = None,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> Collection:
        native = self.native.create_collection(
            name,
            schema=schema,
            configuration=configuration,
            metadata=metadata,
            embedding_function=embedding_function,
            data_loader=data_loader,
        )
        return Collection(native, batch_limit=self.get_max_batch_size)

    def get_or_create_collection(
        self,
        name: str,
        *,
        schema: Schema | None = None,
        configuration: CreateCollectionConfiguration | None = None,
        metadata: CollectionMetadata | None = None,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> Collection:
        native = self.native.get_or_create_collection(
            name,
            schema=schema,
            configuration=configuration,
            metadata=metadata,
            embedding_function=embedding_function,
            data_loader=data_loader,
        )
        return Collection(native, batch_limit=self.get_max_batch_size)

    def get_collection(
        self,
        name: str,
        *,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> Collection:
        native = self.native.get_collection(
            name, embedding_function=embedding_function, data_loader=data_loader
        )
        return Collection(native, batch_limit=self.get_max_batch_size)

    def get_collection_by_id(
        self,
        id: UUID,
        *,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> Collection:
        native = self.native.get_collection_by_id(
            id, embedding_function=embedding_function, data_loader=data_loader
        )
        return Collection(native, batch_limit=self.get_max_batch_size)

    def list_collections(
        self, *, limit: int | None = None, offset: int | None = None
    ) -> list[Collection]:
        found = self.native.list_collections(limit=limit, offset=offset)
        return [
            Collection(native, batch_limit=self.get_max_batch_size) for native in found
        ]

    def count_collections(self) -> int:
        return self.native.count_collections()

    def delete_collection(self, name: str) -> None:
        self.native.delete_collection(name)

    def heartbeat(self) -> int:
        return self.native.heartbeat()

    def get_max_batch_size(self) -> int:
        return self.native.get_max_batch_size()
