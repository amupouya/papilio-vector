# Contributing to Papilio Vector

Use Python 3.11 through 3.14. From the repository root, set up a contributor
environment and run the checks:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade 'pip>=25.1'
python -m pip install --group dev -e '.[chroma,qdrant,dishka]'
python -m ruff check .
python -m ruff format --check .
python -m pyright --pythonpath "$(command -v python)"
python -m pytest
python -m build
python -m twine check --strict dist/*
```

To verify packaging, install the built wheel outside this checkout. CI does
this on all four supported Python versions. The Chroma integration job uses
the wheel's `chroma` extra with a disposable local database and HTTP server on
Python 3.13.

The Qdrant job installs only the `qdrant` extra and tests both the embedded
client and a real Qdrant server. To run the server case locally, set
`PAPILIO_TEST_QDRANT_URL` to a disposable server URL. The test creates and
removes only its own uniquely named collections.

Agree on a caller example and native behavior before implementing an adapter.
Keep project notes and agent guidance out of the committed files and the
source distribution. The foundation has no publishing workflow.
