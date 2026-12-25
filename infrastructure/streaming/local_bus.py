"""Local in-memory topic EventStream implementing astraea.interfaces.EventStream (swappable to Kafka)."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any


class InMemoryEventStream:
    """Deterministic local topic bus for streaming ingestion and temporal graph updates."""

    def __init__(self) -> None:
        self._topics: dict[str, deque[dict[str, Any]]] = defaultdict(deque)

    def publish(self, topic: str, event: dict[str, Any]) -> None:
        self._topics[topic].append(dict(event))

    def consume(self, topic: str, max_items: int = 100) -> list[dict[str, Any]]:
        q = self._topics[topic]
        items: list[dict[str, Any]] = []
        for _ in range(min(max_items, len(q))):
            items.append(q.popleft())
        return items

    def pending_count(self, topic: str) -> int:
        return len(self._topics[topic])
