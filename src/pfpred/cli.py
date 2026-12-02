"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from pfpred import cafa6
from pfpred.labels import CURATED, filter_annotations, summarize
from pfpred.paths import DEFAULT_ROOT, Layout, ReadOnlyOutputError, ensure_not_raw
from pfpred.records import DataFormatError
from pfpred.splits import SplitError, run_clustering
from pfpred.uniprot import read_annotations, read_fasta
from pfpred.vocabulary import DEFAULT_MIN_COUNT, VocabularyError, build_vocabulary_files

GROUNDTRUTH_KINDS = ("NK", "LK", "PK")

EXPECTED: dict[str, int] = {
    "human.proteins": 20429,
    "human.residues": 11417710,
    "human.annotations": 243091,
    "human.terms": 17317,
    "human.proteins_with_labels": 19375,
    "human.excluded_rows": 26819,
    "human.curated.annotations": 216272,
    "human.curated.proteins": 18630,
    "human.curated.terms": 16442,
    "human.curated.F": 46519,
    "human.curated.P": 96961,
    "human.curated.C": 72792,
    "cafa6.train.proteins": 82404,
    "cafa6.train.annotations": 537027,
    "cafa6.train.F": 128452,
    "cafa6.train.P": 250805,
    "cafa6.train.C": 157770,
    "cafa6.species": 1381,
    "gt.NK": 749,
    "gt.LK": 485,
    "gt.PK": 6951,
    "gt.union": 8023,
    "gt.LK_int_PK": 162,
    "gt.in_train": 7219,
    "cafa6.test_sequences": 224121,
}


def collect_counts(layout: Layout) -> dict[str, int]:
    """Read the raw files and return the verification counts."""
    counts: dict[str, int] = {}

    proteins = 0
    residues = 0
    for protein in read_fasta(layout.human_fasta):
        proteins += 1
        residues += len(protein.sequence)
    counts["human.proteins"] = proteins
    counts["human.residues"] = residues

    all_stats = summarize(read_annotations(layout.human_annotations))
    curated_stats = summarize(
        filter_annotations(read_annotations(layout.human_annotations), CURATED)
    )
    counts["human.annotations"] = all_stats.annotations
    counts["human.terms"] = all_stats.terms
    counts["human.proteins_with_labels"] = all_stats.proteins
    counts["human.excluded_rows"] = all_stats.annotations - curated_stats.annotations
    counts["human.curated.annotations"] = curated_stats.annotations
    counts["human.curated.proteins"] = curated_stats.proteins
    counts["human.curated.terms"] = curated_stats.terms
    for aspect in ("F", "P", "C"):
        counts[f"human.curated.{aspect}"] = curated_stats.per_aspect.get(aspect, 0)

    train_stats = summarize(cafa6.read_terms(layout.cafa6_train_terms))
    counts["cafa6.train.proteins"] = train_stats.proteins
    counts["cafa6.train.annotations"] = train_stats.annotations
    for aspect in ("F", "P", "C"):
        counts[f"cafa6.train.{aspect}"] = train_stats.per_aspect.get(aspect, 0)

    taxonomy = cafa6.read_taxonomy(layout.cafa6_train_taxonomy)
    counts["cafa6.species"] = len(set(taxonomy.values()))

    groundtruth = {
        kind: cafa6.groundtruth_proteins(layout.cafa6_groundtruth(kind))
        for kind in GROUNDTRUTH_KINDS
    }
    union = set().union(*groundtruth.values())
    counts["gt.NK"] = len(groundtruth["NK"])
    counts["gt.LK"] = len(groundtruth["LK"])
    counts["gt.PK"] = len(groundtruth["PK"])
    counts["gt.union"] = len(union)
    counts["gt.LK_int_PK"] = len(groundtruth["LK"] & groundtruth["PK"])
    counts["gt.in_train"] = len(union & taxonomy.keys())

    counts["cafa6.test_sequences"] = sum(
        1 for _ in cafa6.read_sequences(layout.cafa6_test_sequences)
    )
    return counts


def compare(actual: Mapping[str, int], expected: Mapping[str, int] = EXPECTED) -> list[str]:
    """Return one message per missing, unexpected, or drifting key."""
    problems: list[str] = []
    for key in sorted(expected):
        if key not in actual:
            problems.append(f"{key}: missing")
        elif actual[key] != expected[key]:
            problems.append(f"{key}: expected {expected[key]}, got {actual[key]}")
    for key in sorted(set(actual) - set(expected)):
        problems.append(f"{key}: unexpected")
    return problems


def _print_table(counts: Mapping[str, int]) -> None:
    width = max((len(key) for key in counts), default=0)
    for key in sorted(counts):
        print(f"{key:<{width}}  {counts[key]:>9}")


def _preflight_fasta(fasta: Path) -> tuple[int, dict[str, list[str]]]:
    from pfpred.features.esm2 import ALPHABET

    problems: dict[str, list[str]] = {}
    seen: set[str] = set()
    for protein in read_fasta(fasta):
        if protein.accession in seen or not protein.sequence:
            raise ValueError(f"duplicate accession or empty sequence: {protein.accession}")
        seen.add(protein.accession)
        unsupported = sorted(set(protein.sequence) - ALPHABET)
        if unsupported:
            problems[protein.accession] = unsupported
    if not seen:
        raise ValueError("empty FASTA")
    return len(seen), problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pfpred")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="check raw data against documented counts")
    verify.add_argument(
        "--root",
        type=Path,
        default=None,
        help="project root containing data/ (default: PFP_ROOT or the repository)",
    )
    verify.add_argument("--json", action="store_true", help="print counts as JSON")
    verify.add_argument("--no-check", action="store_true", help="print counts without comparing")

    cluster = subparsers.add_parser(
        "cluster", help="cluster Track A proteins and create leakage-safe splits"
    )
    cluster.add_argument(
        "--root",
        type=Path,
        default=None,
        help="project root containing data/ (default: PFP_ROOT or the repository)",
    )
    cluster.add_argument("--seed", type=int, default=42, help="deterministic split seed")
    cluster.add_argument("--mmseqs", default="mmseqs", help="MMseqs2 executable")
    cluster.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output JSON path (default: data/derived/human_split.json)",
    )

    vocab = subparsers.add_parser(
        "vocab", help="build the train-only Track A GO vocabulary and coverage report"
    )
    vocab.add_argument(
        "--root", type=Path, default=None,
        help="project root containing data/ (default: PFP_ROOT or the repository)",
    )
    vocab.add_argument(
        "--min-count", type=int, default=DEFAULT_MIN_COUNT,
        help=f"minimum distinct training proteins per GO term (default: {DEFAULT_MIN_COUNT})",
    )
    vocab.add_argument("--split", type=Path, default=None, help="split JSON path")
    vocab.add_argument("--annotations", type=Path, default=None, help="curated UniProt TSV.GZ path")
    vocab.add_argument("--output", type=Path, default=None, help="vocabulary JSON output path")
    vocab.add_argument("--coverage", type=Path, default=None, help="coverage JSON output path")
    fasta_options = vocab.add_mutually_exclusive_group()
    fasta_options.add_argument(
        "--fasta", type=Path, default=None,
        help="source FASTA for split digest verification (default: Track A FASTA)",
    )
    fasta_options.add_argument(
        "--skip-fasta-check", action="store_true",
        help="explicitly skip verifying the split artifact against its source FASTA",
    )

    preflight = subparsers.add_parser("preflight", help="validate FASTA residues for ESM-2")
    preflight.add_argument("--root", type=Path, default=None)
    preflight.add_argument("--fasta", type=Path, default=None)

    validate_embeddings = subparsers.add_parser(
        "validate-embeddings", help="verify a completed embedding cache without writing"
    )
    validate_embeddings.add_argument("directory", type=Path)
    validate_embeddings.add_argument("--fasta", type=Path, default=None)

    embed = subparsers.add_parser("embed", help="create resumable ESM-2 embeddings")
    embed.add_argument("--root", type=Path, default=None)
    embed.add_argument("--fasta", type=Path, default=None)
    embed.add_argument("--cache-root", type=Path, default=None)
    embed.add_argument("--raw-root", type=Path, default=None)
    embed.add_argument("--device", default="cuda")
    embed.add_argument("--batch-size", type=int, default=1)
    embed.add_argument("--shard-size", type=int, default=512)
    embed.add_argument(
        "--reuse-compatible", action="store_true",
        help="reuse a complete cache with different execution provenance, with a warning",
    )

    args = parser.parse_args(argv)
    root_arg = getattr(args, "root", None)
    layout = Layout(root_arg.expanduser().resolve()) if root_arg else Layout.from_env()

    if args.command == "validate-embeddings":
        from pfpred.features.cache import CacheError, fasta_content_sha256, validate_cache

        try:
            manifest = validate_cache(args.directory)
            if args.fasta:
                from pfpred.paths import sha256_file

                hashes = {fasta_content_sha256(args.fasta)}
                if manifest["identity"]["schema_version"] == 2:
                    hashes.add(sha256_file(args.fasta))
                if manifest["identity"]["fasta_sha256"] not in hashes:
                    raise CacheError("FASTA digest mismatch")
        except (OSError, ValueError, CacheError) as exc:
            print(f"error: embedding validation failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"directory": str(args.directory.resolve()),
                          "identity": manifest["identity"], "final": manifest["final"]}, indent=2))
        return 0

    if args.command == "preflight":
        try:
            count, problems = _preflight_fasta(args.fasta or layout.human_fasta)
            print(json.dumps({"proteins": count, "unsupported": problems}, indent=2))
            return 1 if problems else 0
        except (OSError, ValueError, DataFormatError) as exc:
            print(f"error: preflight failed: {exc}", file=sys.stderr)
            return 1

    if args.command == "embed":
        from pfpred.features.cache import CacheError, build_cache, validate_cache
        from pfpred.features.esm2 import MODEL_ID, MODEL_REVISION, ESM2Embedder

        fasta = args.fasta or layout.human_fasta
        root = args.cache_root or layout.derived / "embeddings"
        raw = args.raw_root or layout.raw
        if args.batch_size < 1 or args.shard_size < 1:
            parser.error("batch-size and shard-size must be positive")
        if args.device != "cpu" and args.device != "cuda" and not (
            args.device.startswith("cuda:") and args.device[5:].isdigit()
        ):
            parser.error("device must be cpu, cuda, or cuda:<index>")
        try:
            ensure_not_raw(root, raw_root=Layout(DEFAULT_ROOT).raw)
            ensure_not_raw(root, raw_root=layout.raw)
            ensure_not_raw(root, raw_root=raw)
            if not fasta.is_file():
                raise FileNotFoundError(f"FASTA not found: {fasta}")
            _, problems = _preflight_fasta(fasta)
            if problems:
                sample = dict(list(problems.items())[:5])
                raise ValueError(
                    f"unsupported residues in {len(problems)} proteins; "
                    f"first {len(sample)} accessions: {sample}; run preflight for the full report"
                )
            import torch
            import transformers

            if args.device.startswith("cuda"):
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is unavailable")
                index = int(args.device[5:]) if ":" in args.device else 0
                if index >= torch.cuda.device_count():
                    raise RuntimeError(f"CUDA device index {index} is unavailable")
            execution = {
                "device": args.device,
                "precision": "cuda-fp16" if args.device.startswith("cuda") else "cpu-fp32",
                "python": platform.python_version(), "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
                "batch_size": str(args.batch_size), "pooling": "fp32",
            }
            directory = build_cache(
                fasta, root, ESM2Embedder(device=args.device, batch_size=args.batch_size),
                execution=execution, model={"id": MODEL_ID, "revision": MODEL_REVISION},
                shard_size=args.shard_size, raw_root=raw, reuse_compatible=args.reuse_compatible,
            )
            manifest = validate_cache(directory)
        except ReadOnlyOutputError as exc:
            parser.error(str(exc))
        except (OSError, ValueError, RuntimeError, ImportError, CacheError) as exc:
            print(f"error: embedding failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"directory": str(directory), "rows": manifest["final"]["rows"],
                          "dimension": manifest["identity"]["dimension"],
                          "dtype": manifest["identity"]["dtype"]}, indent=2))
        return 0

    if args.command == "vocab":
        split_path = args.split.expanduser().resolve() if args.split else layout.human_split
        annotation_path = (
            args.annotations.expanduser().resolve()
            if args.annotations else layout.human_annotations
        )
        vocabulary_path = (
            args.output.expanduser().resolve()
            if args.output else layout.human_vocabulary
        )
        coverage_path = (
            args.coverage.expanduser().resolve()
            if args.coverage else layout.human_coverage
        )
        fasta_path = (
            args.fasta.expanduser().resolve() if args.fasta else layout.human_fasta
        )
        try:
            ensure_not_raw(vocabulary_path, raw_root=layout.raw)
            ensure_not_raw(coverage_path, raw_root=layout.raw)
        except ReadOnlyOutputError as exc:
            parser.error(str(exc))
        if args.skip_fasta_check:
            print(
                "warning: skipping FASTA digest verification; "
                "the artifact will record fasta_verified=false",
                file=sys.stderr,
            )
        try:
            vocab_payload, coverage_payload = build_vocabulary_files(
                annotation_path, split_path,
                vocabulary_path=vocabulary_path,
                coverage_path=coverage_path,
                fasta_path=fasta_path,
                verify_fasta=not args.skip_fasta_check,
                min_count=args.min_count,
            )
        except (OSError, DataFormatError, SplitError, VocabularyError) as exc:
            print(f"error: vocabulary build failed: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote vocabulary to {vocabulary_path}")
        print(f"Wrote coverage report to {coverage_path}")
        print(json.dumps({
            aspect: item["term_count"]
            for aspect, item in vocab_payload["aspects"].items()
        }, indent=2, sort_keys=True))
        print(json.dumps(coverage_payload["aspects"], indent=2, sort_keys=True))
        return 0

    if args.command == "verify":
        counts = collect_counts(layout)
        if args.json:
            print(json.dumps(counts, indent=2, sort_keys=True))
        else:
            _print_table(counts)

        if args.no_check:
            return 0
        problems = compare(counts)
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1 if problems else 0

    output_path = args.output.expanduser().resolve() if args.output else layout.human_split
    try:
        ensure_not_raw(output_path, raw_root=layout.raw)
    except ReadOnlyOutputError as exc:
        parser.error(str(exc))
    try:
        payload = run_clustering(
            layout.human_fasta,
            output_path,
            mmseqs_executable=args.mmseqs,
            seed=args.seed,
        )
    except (
        OSError,
        subprocess.CalledProcessError,
        DataFormatError,
        SplitError,
    ) as exc:
        print(f"error: clustering failed: {exc}", file=sys.stderr)
        return 1

    split = payload["split"]
    print(f"Wrote split assignments to {output_path}")
    print(json.dumps(split, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
