from importlib.metadata import distribution
from importlib.resources import files

from packaging.requirements import Requirement


def test_base_distribution_is_typed_and_independent() -> None:
    package = distribution("papilio-vector")
    assert package.metadata["Requires-Python"] == ">=3.11"
    assert package.metadata["License-Expression"] == "MIT"
    extras = {"chroma": "chromadb", "qdrant": "qdrant-client", "dishka": "dishka"}
    assert set(package.metadata.get_all("Provides-Extra", [])) == set(extras)
    requirements = [Requirement(rule) for rule in package.requires or ()]
    assert {requirement.name for requirement in requirements} == set(extras.values())
    for requirement in requirements:
        marker = requirement.marker
        assert marker is not None
        assert not marker.evaluate({"extra": ""})
        for extra, dependency in extras.items():
            assert marker.evaluate({"extra": extra}) == (requirement.name == dependency)
    assert files("papilio_vector").joinpath("py.typed").is_file()
