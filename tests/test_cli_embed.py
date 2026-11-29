from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from pfpred.cli import main
from pfpred.features import cache, esm2


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_embed_invokes_cache_and_reports(tmp_path, monkeypatch, capsys, device):
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">P1\nAA\n")
    calls = {}
    fake_torch = SimpleNamespace(
        __version__="torch-test",
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="tf-test"))

    class FakeEmbedder:
        def __init__(self, **kwargs):
            calls["embedder"] = kwargs

    def build(*args, **kwargs):
        calls["args"], calls["kwargs"] = args, kwargs
        return tmp_path / "result"

    def validate(path):
        calls["validated"] = path
        return {"final": {"rows": 1}, "identity": {"dimension": 1280, "dtype": "float16"}}

    monkeypatch.setattr(esm2, "ESM2Embedder", FakeEmbedder)
    monkeypatch.setattr(cache, "build_cache", build)
    monkeypatch.setattr(cache, "validate_cache", validate)
    assert (
        main(
            [
                "embed",
                "--root",
                str(tmp_path),
                "--fasta",
                str(fasta),
                "--batch-size",
                "2",
                "--shard-size",
                "7",
                "--device",
                device,
            ]
        )
        == 0
    )
    assert calls["embedder"] == {"device": device, "batch_size": 2}
    assert calls["args"][0] == fasta and calls["kwargs"]["shard_size"] == 7
    assert calls["kwargs"]["model"] == {"id": esm2.MODEL_ID, "revision": esm2.MODEL_REVISION}
    execution = calls["kwargs"]["execution"]
    assert execution["precision"] == ("cpu-fp32" if device == "cpu" else "cuda-fp16")
    assert execution["torch"] == "torch-test"
    assert execution["transformers"] == "tf-test" and execution["python"]
    assert calls["validated"] == tmp_path / "result"
    assert json.loads(capsys.readouterr().out)["rows"] == 1


def test_embed_missing_fasta(tmp_path, capsys):
    assert main(["embed", "--root", str(tmp_path)]) == 1
    assert "FASTA not found" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args", [["--batch-size", "0"], ["--shard-size", "0"], ["--device", "invalid"]]
)
def test_embed_invalid_args(tmp_path, args):
    with pytest.raises(SystemExit) as exc:
        main(["embed", "--root", str(tmp_path), *args])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("available", "device", "error"),
    [
        (False, "cuda", "CUDA is unavailable"),
        (True, "cuda:2", "index 2 is unavailable"),
    ],
)
def test_embed_cuda_errors(tmp_path, monkeypatch, capsys, available, device, error):
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">P1\nAA\n")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: available, device_count=lambda: 1)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    assert main(["embed", "--root", str(tmp_path), "--fasta", str(fasta), "--device", device]) == 1
    assert error in capsys.readouterr().err
