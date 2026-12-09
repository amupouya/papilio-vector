from typing import TypeAlias

from qdrant_client.conversions import common_types as types
from qdrant_client.http import models

QueryInput: TypeAlias = (
    types.PointId
    | list[float]
    | list[list[float]]
    | types.SparseVector
    | types.Query
    | types.NumpyArray
    | types.Document
    | types.Image
    | types.InferenceObject
)


def hybrid_plan(
    dense: list[float],
    sparse: types.SparseVector,
    *,
    dense_name: str,
    sparse_name: str,
    window: int,
    candidates: int | None,
    rrf: models.Rrf | None,
) -> tuple[models.RrfQuery, list[models.Prefetch]]:
    if candidates is None:
        candidates = max(50, window)
    elif candidates < window:
        raise ValueError("candidates must be at least limit + offset")

    prefetch = [
        models.Prefetch(query=dense, using=dense_name, limit=candidates),
        models.Prefetch(query=sparse, using=sparse_name, limit=candidates),
    ]
    return models.RrfQuery(rrf=models.Rrf() if rrf is None else rrf), prefetch
