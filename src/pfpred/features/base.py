"""Interfaces for sequence representations and their factories."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """Transform ordered amino-acid sequences into fixed-width vectors.

    ``fit`` may learn from training sequences only. Frozen representations
    implement it as a no-op. Row ``i`` of ``transform`` corresponds to input
    sequence ``i``; callers retain the associated accessions in that order.
    """

    name: str
    dim: int

    def fit(self, sequences: Sequence[str]) -> None:
        """Fit on training sequences, or do nothing for a frozen embedder."""
        ...

    def transform(self, sequences: Sequence[str]) -> np.ndarray:
        """Return an array of shape ``(len(sequences), dim)`` in input order."""
        ...

    def cache_key(self) -> str:
        """Return the cache key for this representation and its input data.

        ESM-2 keys include model ID, revision, FASTA SHA-256, pooling, and
        maximum length. The implementation is responsible for binding these
        values before returning a key.
        """
        ...


class EmbedderRegistry:
    """Map representation names to factories without loading model libraries."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], Embedder]] = {}

    def register(self, name: str, factory: Callable[[], Embedder]) -> None:
        """Register a callable factory, rejecting empty or duplicate names."""
        if not name or not name.strip():
            raise ValueError("embedder name must not be empty")
        if name in self._factories:
            raise ValueError(f"embedder already registered: {name!r}")
        if not callable(factory):
            raise TypeError("embedder factory must be callable")
        self._factories[name] = factory

    def create(self, name: str) -> Embedder:
        """Construct an embedder by name; raise ValueError for unknown names."""
        try:
            factory = self._factories[name]
        except KeyError as exc:
            raise ValueError(f"unknown embedder: {name!r}") from exc
        return factory()
