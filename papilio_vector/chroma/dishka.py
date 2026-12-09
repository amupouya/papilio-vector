"""Optional application-scoped binding for Chroma collection classes."""

from collections.abc import Awaitable, Callable

from dishka import Provider, Scope

from ._async_client import AsyncChroma
from ._async_collection import AsyncCollection
from ._client import Chroma
from ._collection import Collection


def _opener(store: Chroma, collection: type[Collection]) -> Callable[[], Collection]:
    def open_collection() -> Collection:
        return collection.open(store)

    return open_collection


def _async_opener(
    store: AsyncChroma, collection: type[AsyncCollection]
) -> Callable[[], Awaitable[AsyncCollection]]:
    async def open_collection() -> AsyncCollection:
        return await collection.open(store)

    return open_collection


class CollectionProvider(Provider):
    def __init__(self, store: Chroma, /, *collections: type[Collection]) -> None:
        super().__init__(scope=Scope.APP)
        for collection in collections:
            self.provide(_opener(store, collection), provides=collection)


class AsyncCollectionProvider(Provider):
    def __init__(
        self, store: AsyncChroma, /, *collections: type[AsyncCollection]
    ) -> None:
        super().__init__(scope=Scope.APP)
        for collection in collections:
            self.provide(_async_opener(store, collection), provides=collection)
