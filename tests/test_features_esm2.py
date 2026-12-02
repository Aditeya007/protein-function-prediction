from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from pfpred.features import esm2
from pfpred.features.base import EmbedderRegistry
from pfpred.features.esm2 import ESM2Embedder, register_esm2


class FakeTokenizer:
    unk_token_id = 99
    all_special_ids = [0, 1, 2]

    def __call__(self, inputs, **kwargs):
        if isinstance(inputs, str):
            token = 10 + sorted(esm2.ALPHABET).index(inputs) if inputs in esm2.ALPHABET else 99
            return {"input_ids": [token]}
        import torch

        assert kwargs.get("return_special_tokens_mask") is True
        rows = [[0] + [5 if c == "U" else 3 if c == "A" else 4 for c in s] + [2]
                for s in inputs]
        width = max(map(len, rows))
        ids = [r + [1] * (width - len(r)) for r in rows]
        attention = [[int(x != 1) for x in r] for r in ids]
        special = [[int(x in self.all_special_ids) for x in r] for r in ids]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(attention),
                "special_tokens_mask": torch.tensor(special)}


class FakeModel:
    def __init__(self):
        self.inputs = None

    def __call__(self, **tokens):
        import torch

        assert not torch.is_grad_enabled()
        self.inputs = tokens["input_ids"]
        values = self.inputs.float().unsqueeze(-1).expand(-1, -1, 1280)
        return SimpleNamespace(last_hidden_state=values)


def test_pooling_order_truncation_and_dtype() -> None:
    pytest.importorskip("torch")
    embedder = ESM2Embedder(device="cpu", batch_size=2)
    model = FakeModel()
    embedder._model = model
    embedder._tokenizer = FakeTokenizer()
    result = embedder.transform(["AU", "A" * 1024 + "M"])
    assert result.shape == (2, 1280)
    assert result.dtype == np.float16
    np.testing.assert_array_equal(result[:, 0], [4, 3])
    assert model.inputs.shape == (2, 1026)
    assert embedder.fit(["A"]) is None


def test_pooling_excludes_nonfinite_special_and_padding_tokens() -> None:
    pytest.importorskip("torch")

    class NonfiniteSpecialModel:
        def __call__(self, **tokens):
            ids = tokens["input_ids"]
            values = ids.float().unsqueeze(-1).expand(-1, -1, 1280).clone()
            values[ids == 0] = float("nan")
            values[ids == 1] = float("inf")
            values[ids == 2] = float("-inf")
            return SimpleNamespace(last_hidden_state=values)

    embedder = ESM2Embedder(device="cpu", batch_size=2)
    embedder._model = NonfiniteSpecialModel()
    embedder._tokenizer = FakeTokenizer()
    result = embedder.transform(["AU", "A"])
    assert result.dtype == np.float16
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, np.broadcast_to([[4], [3]], (2, 1280)))


def test_empty_invalid_registry_and_key() -> None:
    embedder = ESM2Embedder(device="cpu")
    assert embedder.transform([]).shape == (0, 1280)
    for value in ("", "a", "A*", "A A"):
        with pytest.raises(ValueError, match="invalid"):
            embedder.transform([value])
    registry = EmbedderRegistry()
    register_esm2(registry, device="cpu")
    assert isinstance(registry.create("esm2"), ESM2Embedder)
    assert embedder.cache_key() == ESM2Embedder(device="cpu").cache_key()


def test_cache_key_tracks_extraction_configuration(monkeypatch) -> None:
    key = ESM2Embedder(device="cpu", batch_size=1).cache_key()
    assert key == ESM2Embedder(device="cuda", batch_size=3).cache_key()
    monkeypatch.setattr(esm2, "MAX_RESIDUES", 1000)
    assert key != ESM2Embedder().cache_key()
    monkeypatch.setattr(esm2, "MAX_RESIDUES", 1024)
    monkeypatch.setattr(esm2, "MODEL_REVISION", "another-revision")
    assert key != ESM2Embedder().cache_key()


class LoadModel:
    def __init__(self, dim=1280):
        self.config = SimpleNamespace(hidden_size=dim)
        self.frozen = None
        self.device = None
        self.evaluated = False

    def requires_grad_(self, value):
        self.frozen = value
        return self

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.evaluated = True
        return self


def install_fakes(monkeypatch, tokenizer, model):
    calls = []
    module = ModuleType("transformers")

    class TokenizerLoader:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(("tokenizer", model_id, kwargs))
            return tokenizer

    class ModelLoader:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(("model", model_id, kwargs))
            return model

    module.AutoTokenizer = TokenizerLoader
    module.AutoModel = ModelLoader
    monkeypatch.setitem(sys.modules, "transformers", module)
    return calls


def test_model_loads_frozen_eval_with_pinned_revision(monkeypatch) -> None:
    pytest.importorskip("torch")
    model = LoadModel()
    calls = install_fakes(monkeypatch, FakeTokenizer(), model)
    embedder = ESM2Embedder(device="cpu")
    embedder._load()
    embedder._load()
    assert model.frozen is False and model.evaluated and model.device == "cpu"
    assert calls == [(name, esm2.MODEL_ID, {"revision": esm2.MODEL_REVISION})
                     for name in ("tokenizer", "model")]


def test_model_rejects_wrong_dimension(monkeypatch) -> None:
    pytest.importorskip("torch")
    install_fakes(monkeypatch, FakeTokenizer(), LoadModel(12))
    with pytest.raises(ValueError, match="hidden size"):
        ESM2Embedder(device="cpu")._load()


@pytest.mark.parametrize("ids", [[99], [0], [5, 6], []])
def test_tokenizer_rejects_unsupported_u(monkeypatch, ids) -> None:
    pytest.importorskip("torch")

    class BadTokenizer(FakeTokenizer):
        def __call__(self, inputs, **kwargs):
            return {"input_ids": ids}

    calls = install_fakes(monkeypatch, BadTokenizer(), LoadModel())
    with pytest.raises(ValueError, match="represent U"):
        ESM2Embedder(device="cpu")._load()
    assert [call[0] for call in calls] == ["tokenizer"]



def test_tokenizer_rejects_unsupported_ambiguous_residue(monkeypatch) -> None:
    pytest.importorskip("torch")

    class BadTokenizer(FakeTokenizer):
        def __call__(self, inputs, **kwargs):
            if inputs == "X":
                return {"input_ids": [self.unk_token_id]}
            return super().__call__(inputs, **kwargs)

    calls = install_fakes(monkeypatch, BadTokenizer(), LoadModel())
    with pytest.raises(ValueError, match="represent X"):
        ESM2Embedder(device="cpu")._load()
    assert [call[0] for call in calls] == ["tokenizer"]


def test_rejects_incorrect_residue_count() -> None:
    pytest.importorskip("torch")

    class BadTokenizer(FakeTokenizer):
        def __call__(self, inputs, **kwargs):
            result = super().__call__(inputs, **kwargs)
            result["attention_mask"][0, 1] = 0
            return result

    embedder = ESM2Embedder(device="cpu")
    embedder._model = FakeModel()
    embedder._tokenizer = BadTokenizer()
    with pytest.raises(ValueError, match="one residue token"):
        embedder.transform(["AU"])


@pytest.mark.parametrize(("value", "message"), [
    (float("nan"), "pooled FP32"),
    (float("inf"), "pooled FP32"),
    (70000.0, "FP16 conversion"),
])
def test_rejects_nonfinite_embeddings(value, message) -> None:
    torch = pytest.importorskip("torch")

    class ValueModel:
        def __call__(self, **tokens):
            shape = (*tokens["input_ids"].shape, 1280)
            return SimpleNamespace(last_hidden_state=torch.full(shape, value))

    embedder = ESM2Embedder(device="cpu")
    embedder._model = ValueModel()
    embedder._tokenizer = FakeTokenizer()
    with pytest.raises(ValueError, match=message):
        embedder.transform(["A"])


def test_pinned_key_and_tokenizer_alias_rejected(monkeypatch):
    assert ESM2Embedder().cache_key() == (
        "35d295c19a7d88f8353866ffdc4eb169b6b78b819edd99cc2b94c53bddc4da5a"
    )

    class AliasingTokenizer(FakeTokenizer):
        def __call__(self, inputs, **kwargs):
            return super().__call__("X" if inputs == "U" else inputs, **kwargs)

    install_fakes(monkeypatch, AliasingTokenizer(), LoadModel())
    with pytest.raises(ValueError, match="represent X"):
        ESM2Embedder(device="cpu")._load()
