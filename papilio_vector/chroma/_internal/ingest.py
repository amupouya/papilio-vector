from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
from dataclasses import dataclass
from itertools import islice

from .._records import Record


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Records and batches acknowledged by Chroma during one import."""

    written: int
    batches: int


class IngestError(RuntimeError):
    """An incomplete import. The source or write error remains its cause."""

    def __init__(self, report: IngestReport, batch_ids: tuple[str, ...] | None) -> None:
        self.report = report
        self.batch_ids = batch_ids
        reason = (
            "could not read the source" if batch_ids is None else "unconfirmed batch"
        )
        super().__init__(
            f"Chroma ingest stopped after {report.written} records: {reason}"
        )


def validate_size(batch_size: int | None, /) -> None:
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")


def bounded_size(requested: int | None, maximum: int | None, /) -> int:
    if maximum is None:
        if requested is None:
            raise ValueError(
                "Pass batch_size when wrapping a native collection directly"
            )
        return requested
    if maximum <= 0:
        raise ValueError("Chroma did not report a positive maximum batch size")
    return maximum if requested is None else min(requested, maximum)


def batches(records: Iterable[Record], size: int, /) -> Iterator[list[Record]]:
    source = iter(records)
    while batch := list(islice(source, size)):
        yield batch
        del batch


async def async_batches(
    records: Iterable[Record] | AsyncIterable[Record], size: int, /
) -> AsyncIterator[list[Record]]:
    if not isinstance(records, AsyncIterable):
        for batch in batches(records, size):
            yield batch
            del batch
        return

    pending: list[Record] = []
    async for record in records:
        pending.append(record)
        if len(pending) == size:
            yield pending
            pending = []
    if pending:
        yield pending
