"""Abstract base class for memory provider adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MemoryStore(ABC):
    """Interface that memory providers must implement.

    Each adapter wraps a provider's native client and normalizes its
    output to a list of dicts with at least 'id', 'text', 'score',
    and 'metadata' keys.
    """

    name: str = "base"

    @abstractmethod
    def search(
        self,
        user_id: str,
        query: str,
        limit: int = 80,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search for memories relevant to the query."""

    @abstractmethod
    def add(
        self,
        user_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a new memory."""

    @abstractmethod
    def update(
        self,
        memory_id: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Update an existing memory's metadata."""

    @abstractmethod
    def delete(self, memory_id: str) -> dict[str, Any]:
        """Delete a memory."""
