"""Resumable, checksummed pooled embeddings.

Use one writer per cache. Mounted Drive may not provide local filesystem
durability: readers must verify checksums after a restart or transfer.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np

from pfpred.features.base import Embedder
from pfpred.io import open_text, write_json_atomic
from pfpred.paths import Layout, ensure_not_raw, sha256_file
from pfpred.uniprot import read_fasta

SCHEMA_VERSION = 3


class CacheError(ValueError):
    """A cache or its input is invalid."""


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_identity(identity: object) -> None:
    if not isinstance(identity, dict):
        raise CacheError("invalid cache identity")
    if (type(identity.get("schema_version")) is not int
            or identity["schema_version"] not in (2, SCHEMA_VERSION)):
        raise CacheError("invalid cache schema")
    for key in ("name", "embedder_key"):
        if not isinstance(identity.get(key), str) or not identity[key].strip():
            raise CacheError(f"invalid identity field: {key}")
    digest = identity.get("fasta_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise CacheError("invalid FASTA digest")
    if identity.get("dtype") != "float16":
        raise CacheError("invalid cache dtype")
    if any(type(identity.get(key)) is not int or identity[key] < 1
           for key in ("dimension", "shard_size")):
        raise CacheError("invalid cache dimensions")
    model, execution = identity.get("model"), identity.get("execution")
    if not isinstance(model, dict) or not isinstance(execution, dict):
        raise CacheError("invalid provenance")
    for values, keys in ((model, ("id", "revision")),
                         (execution, ("device", "precision", "python", "torch", "transformers"))):
        if any(not isinstance(values.get(key), str) or not values[key].strip() for key in keys):
            raise CacheError("missing or invalid provenance field")
    device, precision = execution["device"], execution["precision"]
    if not ((precision == "cpu-fp32" and device == "cpu") or
            (precision == "cuda-fp16" and (device == "cuda" or
             (device.startswith("cuda:") and device[5:].isdigit())))):
        raise CacheError("device and precision do not agree")


def fasta_content_sha256(path: Path) -> str:
    """Hash decompressed UTF-8 FASTA content without normalizing line endings."""
    digest = hashlib.sha256()
    with open_text(path) as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), ""):
            digest.update(chunk.encode("utf-8"))
    return digest.hexdigest()


def _validate_source_file(manifest: dict) -> None:
    source = manifest.get("source_file")
    if "source_file" not in manifest and manifest["identity"]["schema_version"] == 2:
        return
    if (not isinstance(source, dict) or not isinstance(source.get("name"), str)
            or source["name"] in ("", ".", "..") or "/" in source["name"]
            or "\\" in source["name"]
            or type(source.get("size")) is not int or source["size"] < 1
            or not isinstance(source.get("sha256"), str) or len(source["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in source["sha256"])):
        raise CacheError("invalid source file provenance")


def _valid(path: Path, checksum: str, rows: int, dim: int) -> bool:
    try:
        if sha256_file(path) != checksum:
            return False
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        return array.dtype == np.float16 and array.shape == (rows, dim) and bool(
            all(np.isfinite(array[i:i + 512]).all() for i in range(0, rows, 512))
        )
    except (OSError, ValueError, EOFError):
        return False


def _write_array(path: Path, array: np.ndarray) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_cache(directory: Path) -> dict[str, object]:
    """Read and validate a completed cache, including shards; never write files.

    Orchestration must supply verified model ID, revision and execution
    provenance. This generic validator cannot authenticate that metadata.
    """
    directory = directory.resolve()

    def artifact(name: str) -> Path:
        path = directory / name
        if path.resolve().parent != directory:
            raise CacheError("unsafe artifact path")
        return path

    try:
        manifest = json.loads(artifact("manifest.json").read_text(encoding="utf8"))
        identity = manifest["identity"]
        final = manifest["final"]
        _validate_identity(identity)
        _validate_source_file(manifest)
        rows, dim, size = final["rows"], identity["dimension"], identity["shard_size"]
        if manifest["complete"] is not True or type(rows) is not int or rows < 1:
            raise CacheError("invalid completed cache metadata")
        accessions_path = artifact("accessions.json")
        if sha256_file(accessions_path) != final["accessions_sha256"]:
            raise CacheError("accessions checksum mismatch")
        accessions = json.loads(accessions_path.read_text(encoding="utf8"))["accessions"]
        if (not isinstance(accessions, list) or len(accessions) != rows
                or any(not isinstance(a, str) or not a for a in accessions)
                or len(set(accessions)) != rows
                or _digest(accessions) != final["accession_order_sha256"]):
            raise CacheError("invalid accession order or count")
        if not _valid(artifact("embeddings.npy"), final["embeddings_sha256"], rows, dim):
            raise CacheError("invalid final embeddings")
        matrix = np.load(artifact("embeddings.npy"), mmap_mode="r", allow_pickle=False)
        shards = manifest["shards"]
        if set(shards) != {str(i) for i in range(0, rows, size)}:
            raise CacheError("invalid shard coverage")
        for start in range(0, rows, size):
            entry = shards[str(start)]
            end = min(start + size, rows)
            name = f"shard-{start:08d}-{end:08d}.npy"
            if (entry["file"] != name or entry["start"] != start or entry["end"] != end
                    or entry["accessions_sha256"] != _digest(accessions[start:end])
                    or not isinstance(entry["sequences_sha256"], str)
                    or len(entry["sequences_sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in entry["sequences_sha256"])
                    or not _valid(artifact(name), entry["sha256"], end - start, dim)):
                raise CacheError("invalid shard or accession alignment")
            shard = np.load(artifact(name), mmap_mode="r", allow_pickle=False)
            for offset in range(0, end - start, 512):
                stop = min(offset + 512, end - start)
                if not np.array_equal(matrix[start + offset:start + stop], shard[offset:stop]):
                    raise CacheError("final embeddings differ from shard")
        return manifest
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CacheError(f"invalid or incomplete cache: {exc}") from exc


def build_cache(
    fasta_path: Path,
    cache_root: Path,
    embedder: Embedder,
    *,
    execution: dict[str, str],
    model: dict[str, object],
    shard_size: int = 512,
    raw_root: Path | None = None,
    reuse_compatible: bool = False,
) -> Path:
    """Build or resume a cache and return its directory.

    ``execution`` and ``model`` are required provenance supplied by the caller.
    Execution must include device, precision and runtime versions; changing any
    field produces a new identity. Orchestration must verify model ID, revision
    and execution provenance; this generic layer only records those values.
    Identifiers are held in memory; sequences and vectors are held one shard at
    a time. The caller must use this only with a frozen embedder.
    """
    if shard_size < 1 or embedder.dim < 1:
        raise CacheError("shard_size and dimension must be positive")
    required = ("device", "precision", "python", "torch", "transformers")
    if any(not execution.get(k) for k in required):
        raise CacheError("execution provenance requires device, precision and runtime versions")
    if execution["precision"] not in ("cpu-fp32", "cuda-fp16"):
        raise CacheError("unknown execution precision")
    device = execution["device"]
    if (execution["precision"] == "cpu-fp32" and device != "cpu") or (
        execution["precision"] == "cuda-fp16"
        and not (device == "cuda" or device.startswith("cuda:"))
    ):
        raise CacheError("device and precision do not agree")
    if hasattr(embedder, "device") and str(embedder.device) != device:
        raise CacheError("execution device differs from embedder device")
    if not model.get("id") or not model.get("revision"):
        raise CacheError("model provenance requires id and revision")
    root = ensure_not_raw(cache_root, raw_root=raw_root or Layout.from_env().raw)
    fasta_path = fasta_path.resolve()
    if fasta_path.is_relative_to(root):
        raise CacheError("cache root must not contain the input FASTA")
    source_file_hash = sha256_file(fasta_path)
    source_hash = fasta_content_sha256(fasta_path)
    identity = {"schema_version": SCHEMA_VERSION, "fasta_sha256": source_hash,
                "embedder_key": embedder.cache_key(), "name": embedder.name,
                "dimension": embedder.dim, "dtype": "float16", "execution": execution,
                "model": model, "shard_size": shard_size}
    _validate_identity(identity)
    exact = [(root / _digest(identity), identity)]
    for legacy_hash in dict.fromkeys((source_hash, source_file_hash)):
        legacy = {**identity, "schema_version": 2, "fasta_sha256": legacy_hash}
        exact.append((root / _digest(legacy), legacy))
    resumable = None
    skipped_partial = None
    for exact_dir, exact_identity in exact:
        if not exact_dir.exists():
            continue
        try:
            exact_manifest = json.loads((exact_dir / "manifest.json").read_text(encoding="utf8"))
        except FileNotFoundError as exc:
            if exact_dir.is_dir() and not any(exact_dir.iterdir()):
                continue
            raise CacheError(f"missing manifest in nonempty cache: {exact_dir}") from exc
        except (OSError, ValueError, TypeError) as exc:
            raise CacheError(f"invalid cache manifest: {exact_dir}") from exc
        if not isinstance(exact_manifest, dict) or exact_manifest.get("identity") != exact_identity:
            raise CacheError(f"incompatible cache manifest: {exact_dir}")
        if (not isinstance(exact_manifest.get("shards"), dict)
                or type(exact_manifest.get("complete")) is not bool):
            raise CacheError(f"invalid cache manifest: {exact_dir}")
        _validate_identity(exact_identity)
        _validate_source_file(exact_manifest)
        if exact_manifest.get("complete") is True:
            try:
                validate_cache(exact_dir)
                return exact_dir
            except CacheError:
                # A damaged exact cache may be repaired if no completed cache is usable.
                pass
        elif exact_manifest.get("complete") is False:
            skipped_partial = skipped_partial or exact_dir
        if resumable is None:
            resumable = (exact_dir, exact_identity)
    if root.exists() and reuse_compatible:
        candidates = []
        for candidate in root.iterdir():
            manifest_file = candidate / "manifest.json"
            if not candidate.is_dir() or not manifest_file.is_file():
                continue
            try:
                old = json.loads(manifest_file.read_text(encoding="utf8"))
                old_identity = old["identity"]
                _validate_identity(old_identity)
                legacy_hashes = (source_hash, source_file_hash) if old_identity.get(
                    "schema_version") == 2 else (source_hash,)
                if (old.get("complete") is True and old_identity.get("execution") != execution
                        and old_identity.get("fasta_sha256") in legacy_hashes
                        and all(old_identity.get(k) == v for k, v in identity.items()
                                if k not in ("execution", "schema_version", "fasta_sha256"))):
                    try:
                        validate_cache(candidate)
                    except CacheError:
                        continue
                    candidates.append((candidate, old))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if len(candidates) > 1:
            paths = ", ".join(str(path) for path, _ in candidates)
            raise CacheError(f"multiple compatible caches: {paths}; use a separate cache root")
        if candidates:
            directory, old = candidates[0]
            skipped = (
                f"; skipped incomplete exact cache: {skipped_partial}" if skipped_partial else ""
            )
            warnings.warn(
                f"reusing compatible cache {directory}; cached execution: "
                f"{json.dumps(old['identity']['execution'], sort_keys=True)}; "
                f"requested execution: {json.dumps(execution, sort_keys=True)}"
                + skipped,
                UserWarning, stacklevel=2,
            )
            return directory
    directory, identity = resumable if resumable else exact[0]
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["identity"] != identity or not isinstance(manifest["shards"], dict):
                raise CacheError("incompatible cache manifest")
            _validate_source_file(manifest)
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise CacheError("invalid cache manifest") from exc
    else:
        if any(directory.iterdir()):
            raise CacheError(f"missing manifest in nonempty cache: {directory}")
        manifest = {"identity": identity, "shards": {}, "complete": False,
                    "source_file": {"name": fasta_path.name, "size": fasta_path.stat().st_size,
                                    "sha256": source_file_hash}}
        write_json_atomic(manifest_path, manifest)
    accessions: list[str] = []
    seen: set[str] = set()
    batch = []

    def process() -> None:
        start = len(accessions) - len(batch)
        end = len(accessions)
        key = str(start)
        name = f"shard-{start:08d}-{end:08d}.npy"
        path = directory / name
        accession_hash = _digest(accessions[start:end])
        sequence_hash = _digest([p.sequence for p in batch])
        entry = manifest["shards"].get(key)
        if not (isinstance(entry, dict) and entry.get("start") == start
                and entry.get("end") == end and entry.get("file") == name
                and entry.get("accessions_sha256") == accession_hash
                and entry.get("sequences_sha256") == sequence_hash
                and isinstance(entry.get("sha256"), str)
                and _valid(path, entry["sha256"], end - start, embedder.dim)):
            manifest["complete"] = False
            manifest["shards"].pop(key, None)
            write_json_atomic(manifest_path, manifest)
            try:
                values = embedder.transform([p.sequence for p in batch])
            except ValueError as exc:
                sample = accessions[start:min(end, start + 5)]
                raise CacheError(
                    f"embedding failed in shard {start}:{end}; "
                    f"first {len(sample)} accessions {sample}: {exc}"
                ) from exc
            if (not isinstance(values, np.ndarray) or values.dtype != np.float16
                    or values.shape != (end - start, embedder.dim)
                    or not np.isfinite(values).all()):
                raise CacheError("embedder returned invalid FP16 vectors")
            _write_array(path, values)
            checksum = sha256_file(path)
            if not _valid(path, checksum, end - start, embedder.dim):
                raise CacheError("written shard failed verification")
            manifest["shards"][key] = {"start": start, "end": end, "file": name,
                                       "accessions_sha256": accession_hash,
                                       "sequences_sha256": sequence_hash, "sha256": checksum}
            write_json_atomic(manifest_path, manifest)
        batch.clear()

    for protein in read_fasta(fasta_path):
        if not protein.accession or protein.accession in seen or not protein.sequence:
            raise CacheError("duplicate accession or empty protein sequence")
        seen.add(protein.accession)
        accessions.append(protein.accession)
        batch.append(protein)
        if len(batch) == shard_size:
            process()
    if batch:
        process()
    if not accessions or sha256_file(fasta_path) != source_file_hash:
        raise CacheError("empty or changed FASTA")
    expected = {str(i) for i in range(0, len(accessions), shard_size)}
    if set(manifest["shards"]) != expected:
        raise CacheError("unexpected shard ranges")
    if manifest.get("complete") is True:
        try:
            verified = validate_cache(directory)
            if verified["final"]["accession_order_sha256"] == _digest(accessions):
                return directory
        except CacheError:
            pass
    manifest["complete"] = False
    write_json_atomic(manifest_path, manifest)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        matrix = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16,
                                           shape=(len(accessions), embedder.dim))
        for start in range(0, len(accessions), shard_size):
            entry = manifest["shards"][str(start)]
            end = min(start + shard_size, len(accessions))
            path = directory / entry["file"]
            if (entry["end"] != end or entry["accessions_sha256"] != _digest(accessions[start:end])
                    or not _valid(path, entry["sha256"], end - start, embedder.dim)):
                raise CacheError("shard failed final verification")
            matrix[start:end] = np.load(path, mmap_mode="r", allow_pickle=False)
        matrix.flush()
        del matrix
        checksum = sha256_file(temporary)
        if not _valid(temporary, checksum, len(accessions), embedder.dim):
            raise CacheError("assembled matrix failed verification")
        temporary.replace(directory / "embeddings.npy")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    write_json_atomic(directory / "accessions.json", {"accessions": accessions})
    manifest["final"] = {"rows": len(accessions), "embeddings_sha256": checksum,
                         "accessions_sha256": sha256_file(directory / "accessions.json"),
                         "accession_order_sha256": _digest(accessions)}
    manifest["complete"] = True
    write_json_atomic(manifest_path, manifest)
    return directory
