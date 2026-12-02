from __future__ import annotations

import json
import sys
from pathlib import Path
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
                "--reuse-compatible",
            ]
        )
        == 0
    )
    assert calls["embedder"] == {"device": device, "batch_size": 2}
    assert calls["args"][0] == fasta and calls["kwargs"]["shard_size"] == 7
    assert calls["kwargs"]["reuse_compatible"] is True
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


def test_preflight_reports_all_unsupported_accessions_read_only(tmp_path, capsys):
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">P1\nAX*\n>P2\nBUZO?\n>P3\nACD\n", encoding="utf8")
    before = fasta.read_bytes()
    assert main(["preflight", "--fasta", str(fasta)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report == {"proteins": 3, "unsupported": {"P1": ["*"], "P2": ["?"]}}
    assert fasta.read_bytes() == before


def test_cli_cache_interruption_resume_reuse_and_repair(tmp_path, monkeypatch, capsys):
    import numpy as np

    fasta = tmp_path / "input.fasta"
    fasta.write_text(">P1\nAA\n>P2\nAAA\n>P3\nA\n", encoding="utf8")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="fake"))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="fake"))

    class FakeEmbedder:
        name = "fake"
        dim = 2
        calls = []
        fail = True

        def __init__(self, device, batch_size):
            self.device = device

        def cache_key(self):
            return "fake-v1"

        def transform(self, sequences):
            self.calls.append(list(sequences))
            if self.fail and len(self.calls) == 2:
                raise RuntimeError("interrupted")
            return np.array([[len(s)] * 2 for s in sequences], dtype=np.float16)

    monkeypatch.setattr(esm2, "ESM2Embedder", FakeEmbedder)
    args = [
        "embed",
        "--root",
        str(tmp_path),
        "--fasta",
        str(fasta),
        "--device",
        "cpu",
        "--shard-size",
        "2",
    ]
    assert main(args) == 1
    assert "interrupted" in capsys.readouterr().err
    FakeEmbedder.fail = False
    FakeEmbedder.calls.clear()
    assert main(args) == 0
    directory = tmp_path / "data" / "derived" / "embeddings"
    result = json.loads(capsys.readouterr().out)
    directory = directory / Path(result["directory"]).name
    assert FakeEmbedder.calls == [["A"]]
    assert json.loads((directory / "accessions.json").read_text())["accessions"] == [
        "P1",
        "P2",
        "P3",
    ]
    np.testing.assert_array_equal(np.load(directory / "embeddings.npy")[:, 0], [2, 3, 1])
    FakeEmbedder.calls.clear()
    assert main(args) == 0
    capsys.readouterr()
    assert not FakeEmbedder.calls
    (directory / "shard-00000000-00000002.npy").write_bytes(b"broken")
    assert main(args) == 0
    capsys.readouterr()
    assert FakeEmbedder.calls == [["AA", "AAA"]]
    cache.validate_cache(directory)


def test_preflight_checks_entire_sequence_and_clean_input(tmp_path, capsys):
    from pfpred.cli import main

    fasta = tmp_path / "input.fasta"
    fasta.write_text(">P1\n" + "A" * 1024 + "*\n")
    assert main(["preflight", "--fasta", str(fasta)]) == 1
    assert "P1" in capsys.readouterr().out
    fasta.write_text(">P1\nACU\n")
    assert main(["preflight", "--fasta", str(fasta)]) == 0
    assert json.loads(capsys.readouterr().out)["unsupported"] == {}


def test_embed_limits_large_residue_error_and_points_to_full_report(tmp_path, capsys):
    fasta = tmp_path / "input.fasta"
    fasta.write_text("".join(f">P{i}\nA*\n" for i in range(100)))
    assert main(["embed", "--fasta", str(fasta), "--device", "cpu"]) == 1
    message = capsys.readouterr().err
    assert "100 proteins" in message and "run preflight" in message
    assert "P0" in message and "P99" not in message and len(message) < 500


def test_validate_embeddings_is_read_only(tmp_path, capsys):
    from pfpred.cli import main
    from pfpred.features.cache import build_cache
    from test_features_cache import EXECUTION, MODEL, Fake

    fasta = tmp_path / "input.fasta"
    fasta.write_text(">P1\nAA\n")
    directory = build_cache(fasta, tmp_path / "cache", Fake(), execution=EXECUTION, model=MODEL)
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    assert main(["validate-embeddings", str(directory), "--fasta", str(fasta)]) == 0
    assert json.loads(capsys.readouterr().out)["final"]["rows"] == 1
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}
    fasta.write_text(">P1\nAAA\n")
    assert main(["validate-embeddings", str(directory), "--fasta", str(fasta)]) == 1
