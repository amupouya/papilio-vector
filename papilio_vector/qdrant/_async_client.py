from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

from qdrant_client import AsyncQdrantClient

from ._async_collection import AsyncCollection


class AsyncQdrant:
    """Use a borrowed async Qdrant client or create one with a named constructor."""

    def __init__(self, client: AsyncQdrantClient) -> None:
        self.native = client
        self._owns_client = False

    @classmethod
    def _owned(cls, client: AsyncQdrantClient, /) -> Self:
        store = cls(client)
        store._owns_client = True
        return store

    @classmethod
    def from_url(
        cls,
        url: str,
        /,
        *,
        api_key: str | None = None,
        port: int | None = 6333,
        grpc_port: int = 6334,
        prefer_grpc: bool = False,
        https: bool | None = None,
        prefix: str | None = None,
        timeout: int | None = None,
        grpc_options: Mapping[str, int | str] | None = None,
        headers: dict[str, str] | None = None,
        auth_token_provider: Callable[[], str]
        | Callable[[], Awaitable[str]]
        | None = None,
        check_compatibility: bool = True,
        pool_size: int | None = None,
        cloud_inference: bool = False,
        local_inference_batch_size: int | None = None,
    ) -> Self:
        client = AsyncQdrantClient(
            url=url,
            api_key=api_key,
            port=port,
            grpc_port=grpc_port,
            prefer_grpc=prefer_grpc,
            https=https,
            prefix=prefix,
            timeout=timeout,
            grpc_options=dict(grpc_options) if grpc_options is not None else None,
            headers=headers,
            auth_token_provider=auth_token_provider,
            check_compatibility=check_compatibility,
            pool_size=pool_size,
            cloud_inference=cloud_inference,
            local_inference_batch_size=local_inference_batch_size,
        )
        return cls._owned(client)

    @classmethod
    def memory(cls) -> Self:
        client = AsyncQdrantClient(":memory:")
        return cls._owned(client)

    @classmethod
    def from_path(cls, path: str | Path, /) -> Self:
        client = AsyncQdrantClient(path=str(path))
        return cls._owned(client)

    async def close(self) -> None:
        if self._owns_client:
            self._owns_client = False
            await self.native.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    def collection(self, name: str) -> AsyncCollection:
        """Bind a collection name without creating it or sending a request."""
        return AsyncCollection(self.native, name)
