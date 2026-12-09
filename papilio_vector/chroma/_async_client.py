from typing import Self
from uuid import UUID

from chromadb import AsyncHttpClient
from chromadb.api import AsyncClientAPI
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

from ._async_collection import AsyncCollection


class AsyncChroma:
    """Use Chroma's native asynchronous HTTP client."""

    def __init__(self, client: AsyncClientAPI) -> None:
        self.native = client

    @classmethod
    async def from_url(
        cls,
        url: str,
        /,
        *,
        headers: dict[str, str] | None = None,
        settings: Settings | None = None,
        tenant: str = DEFAULT_TENANT,
        database: str = DEFAULT_DATABASE,
    ) -> Self:
        native = await AsyncHttpClient(
            host=url,
            headers=headers,
            settings=settings,
            tenant=tenant,
            database=database,
        )
        return cls(native)

    async def create_collection(
        self,
        name: str,
        *,
        schema: Schema | None = None,
        configuration: CreateCollectionConfiguration | None = None,
        metadata: CollectionMetadata | None = None,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> AsyncCollection:
        native = await self.native.create_collection(
            name,
            schema=schema,
            configuration=configuration,
            metadata=metadata,
            embedding_function=embedding_function,
            data_loader=data_loader,
        )
        return AsyncCollection(native, batch_limit=self.get_max_batch_size)

    async def get_or_create_collection(
        self,
        name: str,
        *,
        schema: Schema | None = None,
        configuration: CreateCollectionConfiguration | None = None,
        metadata: CollectionMetadata | None = None,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> AsyncCollection:
        native = await self.native.get_or_create_collection(
            name,
            schema=schema,
            configuration=configuration,
            metadata=metadata,
            embedding_function=embedding_function,
            data_loader=data_loader,
        )
        return AsyncCollection(native, batch_limit=self.get_max_batch_size)

    async def get_collection(
        self,
        name: str,
        *,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> AsyncCollection:
        native = await self.native.get_collection(
            name, embedding_function=embedding_function, data_loader=data_loader
        )
        return AsyncCollection(native, batch_limit=self.get_max_batch_size)

    async def get_collection_by_id(
        self,
        id: UUID,
        *,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
        data_loader: DataLoader[Loadable] | None = None,
    ) -> AsyncCollection:
        native = await self.native.get_collection_by_id(
            id, embedding_function=embedding_function, data_loader=data_loader
        )
        return AsyncCollection(native, batch_limit=self.get_max_batch_size)

    async def list_collections(
        self, *, limit: int | None = None, offset: int | None = None
    ) -> list[AsyncCollection]:
        found = await self.native.list_collections(limit=limit, offset=offset)
        return [
            AsyncCollection(native, batch_limit=self.get_max_batch_size)
            for native in found
        ]

    async def count_collections(self) -> int:
        return await self.native.count_collections()

    async def delete_collection(self, name: str) -> None:
        await self.native.delete_collection(name)

    async def heartbeat(self) -> int:
        return await self.native.heartbeat()

    async def get_max_batch_size(self) -> int:
        return await self.native.get_max_batch_size()
