from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_embed.ipynb"
CELLS = json.loads(NOTEBOOK.read_text(encoding="utf8"))["cells"]


def test_notebook_json_and_full_cache_assertions():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf8"))
    assert notebook["nbformat"] == 4
    assert all(isinstance(cell["source"], list) for cell in notebook["cells"])
    validation = source(9)
    assert "5374eb7b23173800a218b9459d6b7ccf23d4a61fa8076d4b8fbcbda3ea427e91" in validation
    assert "0322420ad27dc7622efc69de7636af77f5a0a801e163966c2b0bb32d32b649ce" in validation
    assert "internally valid but differs bitwise" in validation
    assert 'os.path.ismount("/content/drive")' in source(2)


def source(index):
    return "".join(CELLS[index]["source"])


def function(index, name, namespace):
    tree = ast.parse(source(index))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace[name]


def test_notebook_checkout_verifies_sha_and_dirty_status(tmp_path):
    import re

    state = {"head": "a" * 40, "dirty": ""}

    def check_output(command, **kwargs):
        assert kwargs["cwd"] == tmp_path
        return state["head"] if command[1] == "rev-parse" else state["dirty"]

    namespace = {"re": re, "REPO": tmp_path, "EXPECTED_COMMIT": "a" * 40,
                 "subprocess": SimpleNamespace(check_output=check_output)}
    verify = function(2, "verify_checkout", namespace)
    assert verify() == "a" * 40
    for expected, head, dirty in [("", "a" * 40, ""), ("a" * 40, "b" * 40, ""),
                                  ("a" * 40, "a" * 40, "?? unexpected.py")]:
        namespace["EXPECTED_COMMIT"] = expected
        state.update(head=head, dirty=dirty)
        with pytest.raises((RuntimeError, ValueError)):
            verify()


def test_smoke_context_changes_with_input_or_extraction_settings(tmp_path, monkeypatch):
    fasta, smoke = tmp_path / "input", tmp_path / "smoke"
    fasta.write_text("original")
    smoke.write_text("smoke")
    runtime = ["runtime"]
    namespace = {"hashlib": hashlib, "os": os, "verify_checkout": lambda: "a" * 40,
                 "subprocess": SimpleNamespace(check_output=lambda *a, **k: runtime[0]),
                 "REPO": tmp_path, "FASTA": fasta, "SMOKE_FASTA": smoke,
                 "SMOKE_CACHE": tmp_path / "sc", "FULL_CACHE": tmp_path / "fc",
                 "EMBED_OPTIONS": ("--device", "cuda"), "REUSE_COMPATIBLE": False}
    context = function(8, "smoke_context", namespace)
    initial = context()
    namespace["REUSE_COMPATIBLE"] = True
    assert context() != initial
    namespace["REUSE_COMPATIBLE"] = False
    fasta.write_text("changed")
    assert context() != initial
    fasta.write_text("original")
    smoke.write_text("changed")
    assert context() != initial
    smoke.write_text("smoke")
    namespace["EMBED_OPTIONS"] = ("--device", "cpu")
    assert context() != initial
    namespace["EMBED_OPTIONS"] = ("--device", "cuda")
    runtime[0] = "different-runtime"
    assert context() != initial
    runtime[0] = "runtime"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "different")
    assert context() != initial


def test_notebook_reuse_option_is_explicit(tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(check_returncode=lambda: None, stdout='{"directory": "cache"}',
                               stderr="")

    namespace = {"verify_checkout": lambda: None, "REPO": tmp_path,
                 "EMBED_OPTIONS": ("--device", "cpu"), "REUSE_COMPATIBLE": False,
                 "subprocess": SimpleNamespace(run=run, PIPE=-1), "json": json, "sys": sys}
    invoke = function(8, "run_embed", namespace)
    invoke(tmp_path / "input", tmp_path / "cache")
    assert "--reuse-compatible" not in calls[-1]
    namespace["REUSE_COMPATIBLE"] = True
    invoke(tmp_path / "input", tmp_path / "cache")
    assert "--reuse-compatible" in calls[-1]
    assert "REUSE_COMPATIBLE = True" in source(8)


def test_notebook_embed_displays_warnings_and_failure_details(tmp_path, capsys):
    def failed():
        raise subprocess.CalledProcessError(7, ["pfpred", "embed"])

    result = SimpleNamespace(check_returncode=failed, stdout="",
                             stderr="cache warning\nerror detail\n")
    namespace = {"verify_checkout": lambda: None, "REPO": tmp_path, "sys": sys,
                 "EMBED_OPTIONS": (), "REUSE_COMPATIBLE": True, "json": json,
                 "subprocess": SimpleNamespace(run=lambda *a, **k: result, PIPE=-1,
                                               CalledProcessError=subprocess.CalledProcessError)}
    invoke = function(8, "run_embed", namespace)
    with pytest.raises(RuntimeError, match="exit code 7"):
        invoke(tmp_path / "input", tmp_path / "cache")
    assert "cache warning\nerror detail" in capsys.readouterr().err


def test_full_run_requires_current_successful_smoke(tmp_path):
    cache = tmp_path / "smoke-cache"
    cache.mkdir()
    (cache / "artifact").write_text("ok")
    current = ["original"]
    calls = []
    namespace = {"Path": Path, "SMOKE_ATTEMPT": "original", "SMOKE_SUCCESS": None,
                 "smoke_context": lambda: current[0], "smoke": {"directory": str(cache)},
                 "SMOKE_FASTA": tmp_path / "smoke", "FASTA": tmp_path / "input",
                 "SMOKE_CACHE": cache,
                 "FULL_CACHE": tmp_path / "full", "REPO": tmp_path,
                 "run_embed": lambda *args: calls.append("embed") or {"directory": str(cache)},
                 "check_input": lambda: calls.append("preflight"),
                 "subprocess": SimpleNamespace(run=lambda *a, **k: calls.append("validate"))}
    full = source(11).replace("RUN_FULL = False", "RUN_FULL = True")
    with pytest.raises(RuntimeError, match="successful smoke"):
        exec(full, namespace)
    assert not calls
    # Exercise the real validation cell, including the actual reuse comparison.
    namespace["run_embed"] = lambda *args: {"directory": str(cache)}
    exec(source(9), namespace)
    assert namespace["SMOKE_SUCCESS"] == "original"
    current[0] = "changed"
    with pytest.raises(RuntimeError, match="successful smoke"):
        exec(full, namespace)
    current[0] = "original"
    namespace["run_embed"] = lambda *args: calls.append("embed") or {"directory": str(cache)}
    exec(full, namespace)
    assert calls[-3:] == ["preflight", "embed", "validate"]


def test_failed_smoke_validation_clears_previous_success(tmp_path):
    namespace = {"SMOKE_SUCCESS": "old", "SMOKE_ATTEMPT": "old",
                 "smoke_context": lambda: "changed"}
    with pytest.raises(RuntimeError, match="changed"):
        exec(source(9), namespace)
    assert namespace["SMOKE_SUCCESS"] is None


def test_failed_artifact_validation_does_not_authorize_full_run(tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError("artifact validation failed")

    namespace = {"SMOKE_SUCCESS": "old", "SMOKE_ATTEMPT": "old",
                 "smoke_context": lambda: "old", "smoke": {"directory": "unused"},
                 "SMOKE_FASTA": tmp_path / "smoke", "REPO": tmp_path,
                 "subprocess": SimpleNamespace(run=fail)}
    with pytest.raises(RuntimeError, match="artifact validation failed"):
        exec(source(9), namespace)
    assert namespace["SMOKE_SUCCESS"] is None


def test_failed_new_inference_cannot_reuse_a_previous_attempt(tmp_path):
    fasta, smoke = tmp_path / "input", tmp_path / "smoke"
    fasta.write_text("input")
    smoke.write_text("smoke")

    def fail(*args, **kwargs):
        raise RuntimeError("inference failed")

    namespace = {"hashlib": hashlib, "os": os, "verify_checkout": lambda: "a" * 40,
                 "REPO": tmp_path, "FASTA": fasta, "SMOKE_FASTA": smoke,
                 "Path": Path, "SMOKE_CACHE_ROOT": tmp_path / "sc",
                 "FULL_CACHE": tmp_path / "fc",
                 "SMOKE_ATTEMPT": "old", "SMOKE_SUCCESS": "old", "smoke": {"old": True},
                 "subprocess": SimpleNamespace(check_output=lambda *a, **k: "runtime",
                                               run=fail, PIPE=-1)}
    with pytest.raises(RuntimeError, match="inference failed"):
        exec(source(8), namespace)
    assert namespace["SMOKE_SUCCESS"] is None
    assert namespace["SMOKE_ATTEMPT"] is None
    assert namespace["smoke"] is None
    with pytest.raises(RuntimeError, match="changed"):
        exec(source(9), namespace)


def test_each_smoke_attempt_uses_fresh_cache_before_reuse(tmp_path):
    fasta, smoke = tmp_path / "input", tmp_path / "smoke"
    fasta.write_text("input")
    smoke.write_text("smoke")
    root = tmp_path / "smoke-cache"
    old = root / "old-cache"
    old.mkdir(parents=True)
    (old / "manifest.json").write_text("previous cache")
    calls = []

    def run(command, **kwargs):
        if "embed" not in command:
            return SimpleNamespace()
        cache = Path(command[command.index("--cache-root") + 1])
        result = cache / "identity"
        fresh = not result.exists()
        calls.append((cache, fresh))
        result.mkdir(exist_ok=True)
        if fresh:
            (result / "manifest.json").write_text("generated")
        return SimpleNamespace(check_returncode=lambda: None, stderr="",
                               stdout=json.dumps({"directory": str(result)}))

    namespace = {"hashlib": hashlib, "json": json, "os": os, "Path": Path, "sys": sys,
                 "verify_checkout": lambda: "a" * 40, "REPO": tmp_path,
                 "FASTA": fasta, "SMOKE_FASTA": smoke, "SMOKE_CACHE_ROOT": root,
                 "FULL_CACHE": tmp_path / "full", "subprocess": SimpleNamespace(
                     check_output=lambda *a, **k: "runtime", run=run, PIPE=-1)}
    exec(source(8), namespace)
    exec(source(9), namespace)
    assert namespace["SMOKE_SUCCESS"] is not None
    exec(source(8), namespace)
    exec(source(9), namespace)
    assert [fresh for _, fresh in calls] == [True, False, True, False]
    assert calls[0][0] == calls[1][0] and calls[2][0] == calls[3][0]
    assert calls[0][0] != calls[2][0]
    assert (old / "manifest.json").read_text() == "previous cache"
