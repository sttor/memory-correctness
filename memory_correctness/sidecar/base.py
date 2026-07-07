"""Abstract base class for sidecar metadata stores."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class SidecarStore(ABC):
    """Interface for correctness metadata storage.

    The sidecar stores correctness metadata that supplements
    provider-stored memory data.  It is keyed by (backend, backend_memory_id).
    """

    @abstractmethod
    def get(self, backend: str, backend_memory_id: str) -> dict[str, Any] | None:
        """Retrieve sidecar metadata for a memory.

        Returns None if no metadata exists.
        """

    @abstractmethod
    def get_by_id(self, meta_id: str) -> dict[str, Any] | None:
        """Retrieve sidecar metadata by its own ID."""

    @abstractmethod
    def insert(self, metadata: dict[str, Any]) -> str:
        """Insert new sidecar metadata. Returns the generated ID."""

    @abstractmethod
    def update(self, meta_id: str, patch: dict[str, Any]) -> None:
        """Update sidecar metadata fields."""

    @abstractmethod
    def find_conflicts(
        self,
        user_id: str,
        subject: str | None,
        predicate: str | None,
        scope: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Find existing metadata that may conflict with a new memory."""

    @abstractmethod
    def list_for_user(
        self,
        user_id: str,
        backend: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List sidecar metadata for a user."""

    @abstractmethod
    def sweep(
        self,
        *,
        terminal_age_days: int = 30,
    ) -> dict[str, Any]:
        """Remove sidecar rows in terminal states older than the threshold.

        Terminal states: superseded, silent, deleted, expired.

        A row's terminal age is measured from its ``updated_at`` timestamp,
        which is set when the row transitions to a terminal status.

        Args:
            terminal_age_days: Remove terminal rows whose ``updated_at``
                is older than this many days ago. Default 30.

        Returns:
            A dict with at least ``{"removed": <int>}``.
        """
