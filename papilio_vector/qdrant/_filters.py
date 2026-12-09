from qdrant_client.http.models import FieldCondition, MatchValue


def match(key: str, value: str | int | bool, /) -> FieldCondition:
    """Build a native equality condition for a payload field."""
    condition = MatchValue(value=value)
    return FieldCondition(key=key, match=condition)
