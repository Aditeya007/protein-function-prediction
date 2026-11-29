"""Frozen ESM-2 sequence representations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import numpy as np

from pfpred.features.base import EmbedderRegistry

MODEL_ID = "facebook/esm2_t33_650M_UR50D"
MODEL_REVISION = "08e4846e537177426273712802403f7ba8261b6c"
MAX_RESIDUES = 1024
ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYUBZOX")


class ESM2Embedder:
    """Frozen ESM-2, pooling residue tokens in FP32 and returning FP16."""

    name = "esm2"
    dim = 1280

    def __init__(self, *, device: str = "cuda", batch_size: int = 1) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._tokenizer = None

    def fit(self, sequences: Sequence[str]) -> None:
        """Frozen representations do not fit parameters."""

    def cache_key(self) -> str:
        config = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "max_residues": MAX_RESIDUES,
            "truncation": "prefix",
            "pooling": "residue_mean_fp32",
            "output": "float16",
            "selenocysteine": "preserve",
            "schema": 1,
        }
        return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("ESM-2 requires the optional embed dependencies") from exc
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        for residue in ("U", *sorted(ALPHABET - {"U"})):
            ids = tokenizer(residue, add_special_tokens=False)["input_ids"]
            if (
                len(ids) != 1
                or ids[0] == tokenizer.unk_token_id
                or ids[0] in tokenizer.all_special_ids
            ):
                raise ValueError(f"tokenizer cannot represent {residue} as a residue")
        model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        if model.config.hidden_size != self.dim:
            raise ValueError("unexpected ESM-2 hidden size")
        model.requires_grad_(False)
        model.to(self.device)
        if str(self.device).startswith("cuda"):
            model.half()
        model.eval()
        self._tokenizer, self._model = tokenizer, model

    def transform(self, sequences: Sequence[str]) -> np.ndarray:
        if isinstance(sequences, str):
            raise ValueError("sequences must be an ordered collection of strings")
        for i, sequence in enumerate(sequences):
            if not isinstance(sequence, str) or not sequence or not set(sequence) <= ALPHABET:
                raise ValueError(f"invalid amino-acid sequence at index {i}")
        if not sequences:
            return np.empty((0, self.dim), dtype=np.float16)
        self._load()
        import torch

        output = []
        for start in range(0, len(sequences), self.batch_size):
            batch = [s[:MAX_RESIDUES] for s in sequences[start : start + self.batch_size]]
            tokens = self._tokenizer(
                batch,
                padding=True,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            mask = tokens.pop("special_tokens_mask")
            residue_mask = tokens["attention_mask"].bool() & ~mask.bool()
            counts = residue_mask.sum(dim=1)
            if counts.tolist() != [len(s) for s in batch]:
                raise ValueError("tokenizer did not produce one residue token per amino acid")
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            residue_mask = residue_mask.to(self.device)
            counts = counts.to(self.device)
            with torch.inference_mode():
                hidden = self._model(**tokens).last_hidden_state
                pooled = hidden.float().masked_fill(~residue_mask.unsqueeze(-1), 0).sum(dim=1)
                pooled = pooled / counts.unsqueeze(-1)
            values = pooled.cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("non-finite pooled FP32 embeddings")
            with np.errstate(over="ignore", invalid="ignore"):
                values = values.astype(np.float16)
            if not np.isfinite(values).all():
                raise ValueError("non-finite embeddings after FP16 conversion")
            output.append(values)
        return np.concatenate(output, axis=0)


def register_esm2(registry: EmbedderRegistry, *, device: str = "cuda", batch_size: int = 1) -> None:
    """Register a factory without loading optional dependencies or model weights."""
    registry.register(ESM2Embedder.name, lambda: ESM2Embedder(device=device, batch_size=batch_size))
