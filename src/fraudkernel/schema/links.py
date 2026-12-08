"""Links between entities that share an identity attribute value."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from .models import EntityAttribute

__all__ = ["shared_attribute_groups"]


def shared_attribute_groups(
    attributes: Iterable[EntityAttribute], *, min_entities: int = 2
) -> dict[tuple[str, str], list[tuple[str, int]]]:
    """Group entities by identical attribute values.

    Returns ``{(name, value_hash): [(entity_type, entity_id), ...]}`` for every value held by at least ``min_entities``
    distinct entities. Each list is sorted, so the result is deterministic. Two accounts in one group are linked.
    """
    seen: dict[tuple[str, str], set[tuple[str, int]]] = defaultdict(set)
    for a in attributes:
        seen[(a.name, a.value_hash)].add((a.entity_type, a.entity_id))
    return {k: sorted(v) for k, v in sorted(seen.items()) if len(v) >= min_entities}
