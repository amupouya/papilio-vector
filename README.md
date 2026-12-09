<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amupouya/papilio-vector/main/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/amupouya/papilio-vector/main/assets/logo-light.svg" width="540" alt="Papilio Vector">
  </picture>
  <h1>Papilio Vector</h1>
  <p>Typed vector database tools for modular Python applications.</p>
  <p>
    <a href="https://pypi.org/project/papilio-vector/"><img alt="Published version on PyPI" src="https://img.shields.io/pypi/v/papilio-vector?color=7351C9"></a>
    <a href="https://github.com/amupouya/papilio-vector/actions/workflows/ci.yml"><img alt="CI status on main" src="https://github.com/amupouya/papilio-vector/actions/workflows/ci.yml/badge.svg?branch=main&amp;event=push"></a>
    <a href="https://t.me/papilio_framework"><img alt="Papilio Telegram channel" src="https://img.shields.io/badge/Telegram-Papilio-26A5E4?logo=telegram&amp;logoColor=white"></a>
    <a href="https://pypi.org/project/papilio-vector/"><img alt="Python 3.11–3.14" src="https://img.shields.io/badge/Python-3.11%E2%80%933.14-3776AB?logo=python&amp;logoColor=white"></a>
    <a href="https://github.com/amupouya/papilio-vector/blob/main/LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-7C3AED"></a>
  </p>
  <p><a href="https://github.com/amupouya/papilio-vector/blob/main/docs/README.md">Documentation</a> · <a href="https://github.com/amupouya/papilio-vector/releases">Releases</a> · <a href="https://github.com/amupouya/papilio-vector/blob/main/CHANGELOG.md">Changelog</a> · <a href="https://github.com/amupouya/papilio-vector/blob/main/README.fa.md">فارسی</a></p>
</div>

Store and search vectors while each feature works with its own typed
collection. The application opens the client once and can pass collections
directly or through Dishka. Papilio Vector does not choose an embedding model
or require a web framework.

| Install from PyPI | What you get |
| --- | --- |
| `python -m pip install 'papilio-vector[chroma]'` | [Chroma](https://github.com/amupouya/papilio-vector/blob/main/docs/chroma.md) for local or HTTP collections, record-shaped writes, bounded imports, and filtered dense search |
| `python -m pip install 'papilio-vector[qdrant]'` | [Qdrant](https://github.com/amupouya/papilio-vector/blob/main/docs/qdrant.md) for native points, filtered and grouped results, hybrid retrieval, and cursor scans |

## Quickstart

Both examples use supplied vectors and start in memory. The [Chroma quickstart](https://github.com/amupouya/papilio-vector/blob/main/docs/chroma.md)
and the [Qdrant hybrid quickstart](https://github.com/amupouya/papilio-vector/blob/main/docs/qdrant.md#named-vectors-and-hybrid-search)
print `install` even when a draft is a closer match. For feature-owned
collections and optional injection, see [Modular collections](https://github.com/amupouya/papilio-vector/blob/main/docs/modules.md).

## Project

Powered by [Chroma](https://www.trychroma.com/), [Qdrant](https://qdrant.tech/),
and optional [Dishka](https://github.com/reagento/dishka). See the
[contributor guide](https://github.com/amupouya/papilio-vector/blob/main/CONTRIBUTING.md) to run checks locally.

## License

[MIT](https://github.com/amupouya/papilio-vector/blob/main/LICENSE)
