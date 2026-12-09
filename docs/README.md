# Papilio Vector documentation

Papilio Vector is a standalone Python library for vector databases. Its
scope is collections, vector records, native queries, and client composition.
Embedding model selection, ingestion policy, and answer generation are
outside this library.

Use the [Chroma guide](chroma.md) to store and query typed records with a
synchronous local client or a native async HTTP client, without setting up
an embedding model. Use the [Qdrant guide](qdrant.md) to bind a collection
for a feature and query native points and payload filters. Both adapters are
available from a source checkout. The package has not been published to PyPI.

See [modular collections](modules.md) to define fields beside a feature,
deploy collections explicitly, and optionally inject them with Dishka.

The base package supports Python 3.11 through 3.14. See the
[contributor guide](../CONTRIBUTING.md) to verify a local wheel.
