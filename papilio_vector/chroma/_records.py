from dataclasses import dataclass

from chromadb.api.types import URI, Document, Embedding, Image, Metadata, PyEmbedding


@dataclass(frozen=True, slots=True)
class Record:
    """One Chroma record. Omitted values retain native write semantics."""

    id: str
    embedding: Embedding | PyEmbedding | None = None
    document: Document | None = None
    metadata: Metadata | None = None
    uri: URI | None = None
    image: Image | None = None


@dataclass(frozen=True, slots=True)
class Hit:
    """A result in native rank order with the unmodified Chroma distance."""

    record: Record
    distance: float | None = None
