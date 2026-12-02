from __future__ import annotations

import json

import numpy as np
import pytest

from pfpred.features.cache import CacheError, build_cache, validate_cache

EXECUTION = {"device": "cpu", "precision": "cpu-fp32", "python": "3", "torch": "fake",
             "transformers": "fake"}
MODEL = {"id": "fake", "revision": "revision"}


class Fake:
    name = "fake"
    dim = 3

    def __init__(self):
        self.calls = []
        self.fail = False

    def cache_key(self):
        return "config"

    def transform(self, sequences):
        self.calls.append(list(sequences))
        if self.fail and len(self.calls) == 2:
            raise RuntimeError("interrupted")
        return np.array([[len(s)] * self.dim for s in sequences], dtype=np.float16)


def run(tmp_path, fake, **kwargs):
    fasta = tmp_path / "input.fasta"
    if not fasta.exists():
        fasta.write_text(">P1\nAA\n>P2\nAAA\n>P3\nA\n", encoding="utf8")
    return build_cache(fasta, tmp_path / "cache", fake,
                       execution=kwargs.pop("execution", EXECUTION),
                       model=MODEL, shard_size=2, **kwargs)


def test_clean_resume_and_assembly(tmp_path):
    fake = Fake()
    directory = run(tmp_path, fake)
    assert fake.calls == [["AA", "AAA"], ["A"]]
    np.testing.assert_array_equal(np.load(directory / "embeddings.npy")[:, 0], [2, 3, 1])
    ids = json.loads((directory / "accessions.json").read_text())["accessions"]
    assert ids == ["P1", "P2", "P3"]
    assert json.loads((directory / "manifest.json").read_text())["complete"] is True
    fake.calls.clear()
    assert run(tmp_path, fake) == directory
    assert fake.calls == []


def test_interrupt_resume(tmp_path):
    fake = Fake()
    fake.fail = True
    with pytest.raises(RuntimeError, match="interrupted"):
        run(tmp_path, fake)
    fake.fail = False
    fake.calls.clear()
    run(tmp_path, fake)
    assert fake.calls == [["A"]]


def test_changed_fasta_does_not_poison_resumed_shards(tmp_path, monkeypatch):
    from pfpred.features import cache

    fasta = tmp_path / "input.fasta"
    original = ">P1\nAA\n>P2\nAAA\n>P3\nA\n"
    fasta.write_text(original, encoding="utf8")
    real_hash = cache.sha256_file
    changed = False

    def change_after_initial_hash(path):
        nonlocal changed
        digest = real_hash(path)
        if path == fasta.resolve() and not changed:
            changed = True
            fasta.write_text(">P1\nAAAAA\n>P2\nAAA\n>P3\nA\n", encoding="utf8")
        return digest

    monkeypatch.setattr(cache, "sha256_file", change_after_initial_hash)
    fake = Fake()
    with pytest.raises(CacheError, match="changed FASTA"):
        run(tmp_path, fake)
    fasta.write_text(original, encoding="utf8")
    fake.calls.clear()
    directory = run(tmp_path, fake)
    assert fake.calls == [["AA", "AAA"], ["A"]]
    np.testing.assert_array_equal(np.load(directory / "embeddings.npy")[:, 0], [2, 3, 1])


@pytest.mark.parametrize("damage", ["checksum", "dtype", "shape", "alignment"])
def test_corrupted_shard_is_regenerated(tmp_path, damage):
    fake = Fake()
    directory = run(tmp_path, fake)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["shards"]["0"]
    path = directory / entry["file"]
    if damage == "alignment":
        entry["accessions_sha256"] = "wrong"
    elif damage == "checksum":
        path.write_bytes(b"broken")
    else:
        from pfpred.paths import sha256_file

        np.save(path, np.zeros((2, 3) if damage == "dtype" else (1, 3),
                               dtype=np.float32 if damage == "dtype" else np.float16))
        entry["sha256"] = sha256_file(path)
    manifest_path.write_text(json.dumps(manifest))
    fake.calls.clear()
    run(tmp_path, fake)
    assert fake.calls == [["AA", "AAA"]]


def test_identity_changes_and_duplicates_rejected(tmp_path):
    fake = Fake()
    first = run(tmp_path, fake)
    second = run(tmp_path, fake, execution={**EXECUTION, "torch": "other"})
    assert first == second
    (tmp_path / "input.fasta").write_text(">P1\nA\n>P1\nA\n", encoding="utf8")
    with pytest.raises(CacheError, match="duplicate"):
        run(tmp_path, fake)


def test_fasta_and_embedder_configuration_change_identity(tmp_path):
    fake = Fake()
    first = run(tmp_path, fake)
    fake.cache_key = lambda: "different"
    second = run(tmp_path, fake)
    assert first != second
    (tmp_path / "input.fasta").write_text(">P1\nAAAA\n", encoding="utf8")
    assert run(tmp_path, fake) != second


def test_completed_fast_path_does_not_write(tmp_path, monkeypatch):
    from pfpred.features import cache

    directory = run(tmp_path, Fake())
    validate_cache(directory)

    def fail(*args, **kwargs):
        pytest.fail("completed cache was rewritten")

    monkeypatch.setattr(cache, "write_json_atomic", fail)
    assert run(tmp_path, Fake()) == directory


@pytest.mark.parametrize("name", ["embeddings.npy", "accessions.json"])
def test_final_corruption_rebuilds_without_inference(tmp_path, name):
    fake = Fake()
    directory = run(tmp_path, fake)
    (directory / name).write_bytes(b"broken")
    with pytest.raises(CacheError):
        validate_cache(directory)
    fake.calls.clear()
    run(tmp_path, fake)
    assert fake.calls == []
    validate_cache(directory)


def test_inconsistent_final_matrix_is_rejected_and_rebuilt(tmp_path):
    from pfpred.paths import sha256_file

    fake = Fake()
    directory = run(tmp_path, fake)
    final_path = directory / "embeddings.npy"
    matrix = np.load(final_path)
    matrix[2, 0] = 42
    np.save(final_path, matrix)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["final"]["embeddings_sha256"] = sha256_file(final_path)
    manifest_path.write_text(json.dumps(manifest))
    before = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    with pytest.raises(CacheError, match="final embeddings differ from shard"):
        validate_cache(directory)
    assert before == {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    fake.calls.clear()
    assert run(tmp_path, fake) == directory
    assert fake.calls == []
    validate_cache(directory)
    np.testing.assert_array_equal(np.load(final_path)[:, 0], [2, 3, 1])


@pytest.mark.parametrize("damage", ["incomplete", "rows", "path"])
def test_invalid_manifest_metadata(tmp_path, damage):
    directory = run(tmp_path, Fake())
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    if damage == "incomplete":
        manifest["complete"] = False
    elif damage == "rows":
        manifest["final"]["rows"] = True
    else:
        manifest["shards"]["0"]["file"] = "../outside.npy"
    path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError):
        validate_cache(directory)


@pytest.mark.parametrize(("section", "key"), [
    (None, "schema_version"), (None, "fasta_sha256"), (None, "embedder_key"),
    (None, "name"), (None, "dimension"), (None, "dtype"), (None, "shard_size"),
    ("model", "id"), ("model", "revision"), ("execution", "device"),
    ("execution", "precision"), ("execution", "python"), ("execution", "torch"),
    ("execution", "transformers"),
])
@pytest.mark.parametrize("damage", ["missing", "wrong_type"])
def test_invalid_identity_provenance_is_rejected(tmp_path, section, key, damage):
    directory = run(tmp_path, Fake())
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    identity = manifest["identity"]
    fields = identity[section] if section else identity
    if damage == "missing":
        del fields[key]
    else:
        fields[key] = {} if key not in ("dimension", "shard_size", "schema_version") else True
    path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError):
        validate_cache(directory)


@pytest.mark.parametrize("change", [
    {"device": "cuda", "precision": "cpu-fp32"},
    {"device": "cuda:invalid", "precision": "cuda-fp16"},
    {"device": "cpu", "precision": "cuda-fp16"},
])
def test_invalid_execution_provenance_is_rejected(tmp_path, change):
    directory = run(tmp_path, Fake())
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["identity"]["execution"].update(change)
    path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError):
        validate_cache(directory)


@pytest.mark.parametrize(("section", "key", "value"), [
    (None, "fasta_sha256", "z" * 64), (None, "embedder_key", ""),
    ("model", "revision", " "), ("execution", "python", ""),
    (None, "model", []), (None, "execution", None),
])
def test_malformed_identity_values_are_rejected(tmp_path, section, key, value):
    directory = run(tmp_path, Fake())
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    identity = manifest["identity"]
    fields = identity[section] if section else identity
    fields[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError):
        validate_cache(directory)


def test_final_assembly_interruption_resumes(tmp_path, monkeypatch):
    from pfpred.features import cache

    original = cache.write_json_atomic

    def interrupted(path, payload):
        if path.name == "accessions.json":
            raise RuntimeError("interrupted final assembly")
        original(path, payload)

    fake = Fake()
    monkeypatch.setattr(cache, "write_json_atomic", interrupted)
    with pytest.raises(RuntimeError):
        run(tmp_path, fake)
    monkeypatch.setattr(cache, "write_json_atomic", original)
    fake.calls.clear()
    validate_cache(run(tmp_path, fake))
    assert fake.calls == []


def test_gzip_and_plain_content_reuse_identity(tmp_path):
    import gzip
    import hashlib

    data = b">P1\nAA\n>P2\nAAA\n"
    plain = tmp_path / "input.fasta"
    compressed = tmp_path / "input.fasta.gz"
    plain.write_bytes(data)
    with gzip.open(compressed, "wb") as stream:
        stream.write(data)
    fake = Fake()
    kwargs = dict(execution=EXECUTION, model=MODEL, shard_size=2)
    first = build_cache(plain, tmp_path / "cache", fake, **kwargs)
    fake.calls.clear()
    assert build_cache(compressed, tmp_path / "cache", fake, **kwargs) == first
    assert not fake.calls
    manifest = validate_cache(first)
    assert manifest["identity"]["fasta_sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["source_file"]["sha256"] == hashlib.sha256(data).hexdigest()


def test_incomplete_different_execution_is_rejected(tmp_path):
    fake = Fake()
    fake.fail = True
    with pytest.raises(RuntimeError):
        run(tmp_path, fake)
    with pytest.raises(CacheError, match="different execution"):
        run(tmp_path, Fake(), execution={**EXECUTION, "torch": "new"})


def test_cache_root_cannot_contain_fasta(tmp_path):
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">P1\nA\n")
    with pytest.raises(CacheError, match="contain the input"):
        build_cache(fasta, tmp_path, Fake(), execution=EXECUTION, model=MODEL)


def test_nan_shard_rejected_even_with_updated_checksum(tmp_path):
    from pfpred.paths import sha256_file

    directory = run(tmp_path, Fake())
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["shards"]["0"]
    shard = directory / entry["file"]
    values = np.load(shard)
    values[0, 0] = np.nan
    np.save(shard, values)
    entry["sha256"] = sha256_file(shard)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError, match="invalid shard"):
        validate_cache(directory)


def test_reordered_accessions_rejected_with_updated_file_checksum(tmp_path):
    from pfpred.paths import sha256_file

    directory = run(tmp_path, Fake())
    path = directory / "accessions.json"
    path.write_text(json.dumps({"accessions": ["P2", "P1", "P3"]}))
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["final"]["accessions_sha256"] = sha256_file(path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError, match="accession order"):
        validate_cache(directory)
