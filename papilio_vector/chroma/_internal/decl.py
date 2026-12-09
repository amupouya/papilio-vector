from typing import ClassVar

from chromadb import Schema


class CollectionDecl:
    collection_name: ClassVar[str] = ""
    index_schema: ClassVar[Schema | None] = None

    @classmethod
    def declared_name(cls) -> str:
        if not cls.collection_name:
            raise ValueError(f"Set collection_name on {cls.__name__} first")
        return cls.collection_name
