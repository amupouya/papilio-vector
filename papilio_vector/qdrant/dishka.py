"""Optional application-scoped binding for Qdrant collection classes."""

from collections.abc import Callable

from dishka import Provider, Scope

from ._async_client import AsyncQdrant
from ._async_collection import AsyncCollection
from ._client import Qdrant
from ._collection import Collection


def _binder(store: Qdrant, collection: type[Collection]) -> Callable[[], Collection]:
    def bind_collection() -> Collection:
        return collection.bind(store)

    return bind_collection


def _async_binder(
    store: AsyncQdrant, collection: type[AsyncCollection]
) -> Callable[[], AsyncCollection]:
    def bind_collection() -> AsyncCollection:
        return collection.bind(store)

    return bind_collection


class CollectionProvider(Provider):
    def __init__(self, store: Qdrant, /, *collections: type[Collection]) -> None:
        super().__init__(scope=Scope.APP)
        for collection in collections:
            self.provide(_binder(store, collection), provides=collection)


class AsyncCollectionProvider(Provider):
    def __init__(
        self, store: AsyncQdrant, /, *collections: type[AsyncCollection]
    ) -> None:
        super().__init__(scope=Scope.APP)
        for collection in collections:
            self.provide(_async_binder(store, collection), provides=collection)
