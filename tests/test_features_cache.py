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
    assert first != second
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


def test_incomplete_different_execution_is_skipped(tmp_path):
    fake = Fake()
    fake.fail = True
    with pytest.raises(RuntimeError):
        run(tmp_path, fake)
    fresh = Fake()
    run(tmp_path, fresh, execution={**EXECUTION, "torch": "new"}, reuse_compatible=True)
    assert fresh.calls == [["AA", "AAA"], ["A"]]


def test_cross_execution_reuse_requires_opt_in_and_warns(tmp_path):
    cpu = run(tmp_path, Fake())
    cuda = {**EXECUTION, "device": "cuda", "precision": "cuda-fp16"}
    fake = Fake()
    with pytest.warns(UserWarning, match="cpu-fp32.*cuda-fp16"):
        assert run(tmp_path, fake, execution=cuda, reuse_compatible=True) == cpu
    assert not fake.calls
    other = run(tmp_path, fake, execution=cuda)
    assert other != cpu
    assert fake.calls


def test_completed_exact_cache_wins_over_compatible_cache(tmp_path):
    import warnings

    exact = run(tmp_path, Fake())
    run(tmp_path, Fake(), execution={**EXECUTION, "torch": "other"})
    fake = Fake()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert run(tmp_path, fake, reuse_compatible=True) == exact
    assert not fake.calls and not caught


def test_completed_compatible_cache_wins_over_partial_exact(tmp_path):
    interrupted = Fake()
    interrupted.fail = True
    with pytest.raises(RuntimeError):
        run(tmp_path, interrupted)
    exact = next((tmp_path / "cache").iterdir())
    before = {p.name: p.read_bytes() for p in exact.iterdir()}
    compatible = run(tmp_path, Fake(), execution={**EXECUTION, "torch": "other"})
    fake = Fake()
    with pytest.warns(UserWarning, match="reusing compatible") as warning:
        assert run(tmp_path, fake, reuse_compatible=True) == compatible
    assert str(exact) in str(warning[0].message)
    assert not fake.calls
    assert before == {p.name: p.read_bytes() for p in exact.iterdir()}


def test_empty_identity_directory_is_initialized(tmp_path):
    from pfpred.features.cache import SCHEMA_VERSION, _digest, fasta_content_sha256

    fasta = tmp_path / "input.fasta"
    fasta.write_text(">P1\nAA\n", encoding="utf8")
    fake = Fake()
    identity = {"schema_version": SCHEMA_VERSION, "fasta_sha256": fasta_content_sha256(fasta),
                "embedder_key": fake.cache_key(), "name": fake.name, "dimension": fake.dim,
                "dtype": "float16", "execution": EXECUTION, "model": MODEL, "shard_size": 2}
    directory = tmp_path / "cache" / _digest(identity)
    directory.mkdir(parents=True)
    assert run(tmp_path, fake) == directory
    assert fake.calls == [["AA"]]
    validate_cache(directory)


def test_missing_manifest_with_artifacts_is_rejected_without_writes(tmp_path):
    directory = run(tmp_path, Fake())
    (directory / "manifest.json").unlink()
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    fake = Fake()
    with pytest.raises(CacheError, match="missing manifest in nonempty cache"):
        run(tmp_path, fake)
    assert not fake.calls
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}


@pytest.mark.parametrize("damage", ["corrupt", "mismatch", "missing_shards", "bad_source"])
def test_corrupted_or_mismatched_manifest_is_rejected(tmp_path, damage):
    directory = run(tmp_path, Fake())
    run(tmp_path, Fake(), execution={**EXECUTION, "torch": "other"})
    path = directory / "manifest.json"
    if damage == "corrupt":
        path.write_text("{broken")
    else:
        manifest = json.loads(path.read_text())
        if damage == "mismatch":
            manifest["identity"]["name"] = "other"
        elif damage == "missing_shards":
            del manifest["shards"]
        else:
            manifest["source_file"] = None
        path.write_text(json.dumps(manifest))
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    with pytest.raises(CacheError, match="manifest|source file provenance"):
        run(tmp_path, Fake(), reuse_compatible=True)
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}


def test_partial_exact_resumes_without_compatible_opt_in(tmp_path):
    interrupted = Fake()
    interrupted.fail = True
    with pytest.raises(RuntimeError):
        run(tmp_path, interrupted)
    exact = next((tmp_path / "cache").iterdir())
    run(tmp_path, Fake(), execution={**EXECUTION, "torch": "other"})
    fake = Fake()
    assert run(tmp_path, fake) == exact
    assert fake.calls == [["A"]]


def test_corrupted_exact_cache_does_not_hide_valid_compatible_cache(tmp_path):
    exact = run(tmp_path, Fake())
    compatible = run(tmp_path, Fake(), execution={**EXECUTION, "torch": "other"})
    (exact / "embeddings.npy").write_bytes(b"broken")
    before = {p.name: p.read_bytes() for p in exact.iterdir()}
    fake = Fake()
    with pytest.warns(UserWarning, match="reusing compatible"):
        assert run(tmp_path, fake, reuse_compatible=True) == compatible
    assert not fake.calls
    assert before == {p.name: p.read_bytes() for p in exact.iterdir()}


def test_compatible_lookup_skips_incomplete_and_lists_ambiguous_paths(tmp_path):
    first = run(tmp_path, Fake())
    interrupted = Fake()
    interrupted.fail = True
    with pytest.raises(RuntimeError):
        run(tmp_path, interrupted, execution={**EXECUTION, "torch": "interrupted"})
    third = {**EXECUTION, "torch": "third"}
    with pytest.warns(UserWarning):
        assert run(tmp_path, Fake(), execution=third, reuse_compatible=True) == first
    second = run(tmp_path, Fake(), execution={**EXECUTION, "torch": "second"})
    with pytest.raises(CacheError, match="multiple compatible caches") as error:
        run(tmp_path, Fake(), execution=third, reuse_compatible=True)
    assert str(first) in str(error.value) and str(second) in str(error.value)


@pytest.mark.parametrize("file_hash", [False, True])
def test_schema2_legacy_reuse_without_writing(tmp_path, file_hash):
    import gzip
    import hashlib

    from pfpred.features.cache import _digest

    fasta = tmp_path / "input.fasta.gz"
    data = b">P1\nAA\n"
    with gzip.open(fasta, "wb") as stream:
        stream.write(data)
    root = tmp_path / "cache"
    kwargs = dict(execution=EXECUTION, model=MODEL, shard_size=2)
    directory = build_cache(fasta, root, Fake(), **kwargs)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["identity"]["schema_version"] = 2
    if file_hash:
        manifest["identity"]["fasta_sha256"] = hashlib.sha256(fasta.read_bytes()).hexdigest()
    del manifest["source_file"]
    path.write_text(json.dumps(manifest))
    legacy = root / _digest(manifest["identity"])
    directory.rename(legacy)
    before = {p.name: p.read_bytes() for p in legacy.iterdir()}
    fake = Fake()
    assert build_cache(fasta, root, fake, **kwargs) == legacy
    assert not fake.calls
    assert before == {p.name: p.read_bytes() for p in legacy.iterdir()}
    assert validate_cache(legacy)["identity"]["schema_version"] == 2


def test_schema3_source_provenance_validation(tmp_path):
    directory = run(tmp_path, Fake())
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["source_file"]["sha256"] = "bad"
    path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError, match="source file provenance"):
        validate_cache(directory)


@pytest.mark.parametrize("source", [None, {"name": "..", "size": 1, "sha256": "a" * 64},
                                    {"name": "a\\b", "size": 1, "sha256": "a" * 64},
                                    {"name": "input", "size": 0, "sha256": "a" * 64}])
def test_legacy_source_provenance_cannot_be_null_or_invalid(tmp_path, source):
    directory = run(tmp_path, Fake())
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["identity"]["schema_version"] = 2
    manifest["source_file"] = source
    path.write_text(json.dumps(manifest))
    with pytest.raises(CacheError, match="source file provenance"):
        validate_cache(directory)


@pytest.mark.parametrize("file_hash", [False, True])
def test_incomplete_schema2_resumes_matching_shards(tmp_path, file_hash):
    import gzip

    from pfpred.features.cache import _digest
    from pfpred.paths import sha256_file

    fasta = tmp_path / "input.fasta.gz"
    with gzip.open(fasta, "wb") as stream:
        stream.write(b">P1\nAA\n>P2\nAAA\n>P3\nA\n")
    root = tmp_path / "cache"
    kwargs = dict(execution=EXECUTION, model=MODEL, shard_size=2)
    fake = Fake()
    fake.fail = True
    with pytest.raises(RuntimeError, match="interrupted"):
        build_cache(fasta, root, fake, **kwargs)
    directory = next(root.iterdir())
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["identity"]["schema_version"] = 2
    if file_hash:
        manifest["identity"]["fasta_sha256"] = sha256_file(fasta)
    del manifest["source_file"]
    manifest_path.write_text(json.dumps(manifest))
    legacy = root / _digest(manifest["identity"])
    directory.rename(legacy)
    fake.fail = False
    fake.calls.clear()
    assert build_cache(fasta, root, fake, **kwargs) == legacy
    assert fake.calls == [["A"]]
    assert validate_cache(legacy)["identity"]["schema_version"] == 2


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
