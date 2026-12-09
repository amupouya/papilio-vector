"""Collection-bound operations over the native Qdrant client."""

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    QueryResponse,
    SparseVector,
    SparseVectorParams,
    UpdateResult,
    VectorParams,
)
from qdrant_client.http.models import PointStruct as Point

from . import collections, payload, vectors
from ._async_client import AsyncQdrant
from ._async_collection import AsyncCollection
from ._client import Qdrant
from ._collection import Collection
from ._filters import match

__all__ = [
    "AsyncCollection",
    "AsyncQdrant",
    "AsyncQdrantClient",
    "Collection",
    "Distance",
    "FieldCondition",
    "Filter",
    "MatchValue",
    "Point",
    "Qdrant",
    "QdrantClient",
    "QueryResponse",
    "SparseVector",
    "SparseVectorParams",
    "UpdateResult",
    "VectorParams",
    "collections",
    "match",
    "models",
    "payload",
    "vectors",
]
