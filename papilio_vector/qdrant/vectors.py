"""Named Qdrant vectors with native configuration."""

from dataclasses import dataclass

from qdrant_client.http import models


@dataclass(frozen=True, slots=True, init=False)
class Dense:
    name: str
    config: models.VectorParams

    def __init__(
        self,
        name: str,
        /,
        *,
        size: int,
        distance: models.Distance,
        hnsw_config: models.HnswConfigDiff | None = None,
        quantization_config: models.QuantizationConfig | None = None,
        on_disk: bool | None = None,
        memory: models.Memory | None = None,
        datatype: models.Datatype | None = None,
        multivector_config: models.MultiVectorConfig | None = None,
    ) -> None:
        config = models.VectorParams(
            size=size,
            distance=distance,
            hnsw_config=hnsw_config,
            quantization_config=quantization_config,
            on_disk=on_disk,
            memory=memory,
            datatype=datatype,
            multivector_config=multivector_config,
        )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "config", config)


@dataclass(frozen=True, slots=True, init=False)
class Sparse:
    name: str
    config: models.SparseVectorParams

    def __init__(
        self,
        name: str,
        /,
        *,
        index: models.SparseIndexParams | None = None,
        modifier: models.Modifier | None = None,
    ) -> None:
        config = models.SparseVectorParams(index=index, modifier=modifier)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "config", config)
