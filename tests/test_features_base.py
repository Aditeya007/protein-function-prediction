from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from pfpred.features.base import Embedder, EmbedderRegistry


class FakeFrozenEmbedder:
    name = "fake"
    dim = 2

    def fit(self, sequences: Sequence[str]) -> None:
        pass

    def transform(self, sequences: Sequence[str]) -> np.ndarray:
        return np.array([[len(sequence), sequence.count("M")] for sequence in sequences]).reshape(
            len(sequences), self.dim
        )

    def cache_key(self) -> str:
        return "fake-v1"


def test_fake_embedder_conforms_and_frozen_fit_is_noop() -> None:
    embedder: Embedder = FakeFrozenEmbedder()
    assert isinstance(embedder, Embedder)
    before = embedder.transform(["M", "AA"])
    assert embedder.fit(["MMMM"]) is None
    np.testing.assert_array_equal(embedder.transform(["M", "AA"]), before)
    assert embedder.cache_key() == "fake-v1"


def test_transform_shape_and_input_order() -> None:
    embedder = FakeFrozenEmbedder()
    result = embedder.transform(["MMA", "A", "MM"])
    assert result.shape == (3, embedder.dim)
    np.testing.assert_array_equal(result, [[3, 2], [1, 0], [2, 2]])
    np.testing.assert_array_equal(
        embedder.transform(["MM", "MMA", "A"]), result[[2, 0, 1]]
    )
    assert embedder.transform([]).shape == (0, embedder.dim)


def test_registry_creates_new_instances() -> None:
    registry = EmbedderRegistry()
    registry.register("fake", FakeFrozenEmbedder)
    first = registry.create("fake")
    second = registry.create("fake")
    assert isinstance(first, FakeFrozenEmbedder)
    assert first is not second


def test_registry_rejects_duplicate_and_unknown_names() -> None:
    registry = EmbedderRegistry()
    registry.register("fake", FakeFrozenEmbedder)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("fake", lambda: pytest.fail("replacement factory was used"))
    assert isinstance(registry.create("fake"), FakeFrozenEmbedder)
    with pytest.raises(ValueError, match="unknown embedder"):
        registry.create("missing")


@pytest.mark.parametrize("name", ["", " "])
def test_registry_rejects_empty_names(name: str) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        EmbedderRegistry().register(name, FakeFrozenEmbedder)


def test_registry_defers_factory_construction() -> None:
    calls = []

    def factory() -> Embedder:
        calls.append("created")
        return FakeFrozenEmbedder()

    registry = EmbedderRegistry()
    registry.register("fake", factory)
    assert calls == []
    assert isinstance(registry.create("fake"), FakeFrozenEmbedder)
    assert calls == ["created"]


def test_registry_propagates_factory_exceptions() -> None:
    failure = KeyError("factory failed")

    def factory() -> Embedder:
        raise failure

    registry = EmbedderRegistry()
    registry.register("fake", factory)
    with pytest.raises(KeyError) as caught:
        registry.create("fake")
    assert caught.value is failure


@pytest.mark.parametrize("factory", [None, 42, FakeFrozenEmbedder()])
def test_registry_rejects_non_callable_factories(factory: object) -> None:
    registry = EmbedderRegistry()
    with pytest.raises(TypeError, match="factory must be callable"):
        registry.register("fake", factory)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown embedder"):
        registry.create("fake")
