# Changelog

## 0.1.0

First public release of Papilio Vector. Install Chroma or Qdrant independently
and give each feature its own typed collection without creating a new client
per module.

- Establish the typed Python package, bilingual documentation, and
  installed-wheel CI.
- Add an optional synchronous Chroma integration with collection management,
  record-shaped writes, paged reads, filtered deletes, and grouped searches
  that preserve Chroma's native distances and errors.
- Add `AsyncChroma` and `AsyncCollection` for native Chroma HTTP clients,
  sharing the existing record and result types with the sync adapter.
- Add the independent `qdrant` extra. Bind a collection once, then use native
  Qdrant points, filters, and query results for batch upserts and searches.
- Add Qdrant hybrid search over two named vectors using native RRF, and a
  `match()` helper that builds a native payload equality condition.
- Add optional module-owned collection classes, typed fields, deployment
  plans, and application-scoped Dishka providers for Chroma and Qdrant.
- Add ordered reads with missing positions in Chroma and native upload,
  grouped queries, and alias rollout in Qdrant.
- Add direct HTTP, persistent, and in-memory constructors without requiring
  callers to instantiate native clients themselves.
- Add bounded streaming imports for sync and async Chroma, with confirmed
  progress and the original source or write error preserved on failure.
- Add native async Qdrant client factories, collection operations, deployment,
  and optional application-scoped Dishka binding.
- Add Qdrant ID retrieval, cursor scans, and explicit point and payload
  maintenance for sync and async collections.
