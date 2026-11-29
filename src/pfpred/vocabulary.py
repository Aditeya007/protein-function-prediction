"""Train-only Track A GO vocabularies and label coverage reports."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from numbers import Integral
from pathlib import Path

from pfpred.io import write_json_atomic_many
from pfpred.labels import CURATED, filter_annotations, group_by_aspect
from pfpred.paths import sha256_file
from pfpred.records import VALID_ASPECTS, Annotation, DataFormatError
from pfpred.splits import SPLIT_NAMES, load_split
from pfpred.uniprot import read_annotations

DEFAULT_MIN_COUNT = 5
VOCABULARY_SCHEMA_VERSION = 2
COVERAGE_SCHEMA_VERSION = 4
ASPECT_NAMES = {"F": "MF", "P": "BP", "C": "CC"}
ASPECT_ORDER = ("F", "P", "C")


class VocabularyError(ValueError):
    """Raised when vocabulary inputs or split assignments are inconsistent."""


def build_vocabulary(
    annotations: Iterable[Annotation],
    assignments: Mapping[str, str],
    *,
    min_count: int = DEFAULT_MIN_COUNT,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, object]]]:
    """Fit per-aspect vocabularies on train proteins and report split coverage.

    Counts are distinct protein-term pairs. Validation and test labels are
    inspected only after the vocabulary is fixed and cannot affect selection.
    """
    if not isinstance(min_count, Integral) or isinstance(min_count, bool) or min_count < 1:
        raise VocabularyError("min_count must be an integer >= 1")
    min_count = int(min_count)
    invalid = set(assignments.values()) - set(SPLIT_NAMES)
    if invalid:
        raise VocabularyError(f"unknown split names in assignments: {sorted(invalid)}")

    curated = list(filter_annotations(annotations, CURATED))
    unassigned = {row.entry for row in curated if row.entry not in assignments}
    if unassigned:
        examples = ", ".join(sorted(unassigned)[:5])
        count = len(unassigned)
        noun = "protein" if count == 1 else "proteins"
        verb = "is" if count == 1 else "are"
        raise VocabularyError(
            f"{count} curated annotation {noun} {verb} absent from the split "
            f"(for example: {examples})"
        )

    try:
        grouped = group_by_aspect(curated)
    except DataFormatError as exc:
        raise VocabularyError(str(exc)) from exc

    proteins_in_split = {
        name: sum(label == name for label in assignments.values())
        for name in SPLIT_NAMES
    }
    vocabularies: dict[str, dict[str, int]] = {}
    coverage: dict[str, dict[str, object]] = {}
    for aspect in sorted(VALID_ASPECTS):
        protein_terms = grouped.get(aspect, {})
        split_proteins = {
            name: {
                protein: set(terms) for protein, terms in protein_terms.items()
                if assignments[protein] == name
            }
            for name in SPLIT_NAMES
        }
        train_counts: Counter[str] = Counter(
            term for terms in split_proteins["train"].values() for term in terms
        )
        selected = {
            term: train_counts[term]
            for term in sorted(train_counts)
            if train_counts[term] >= min_count
        }
        vocabularies[aspect] = selected

        split_report: dict[str, object] = {}
        for split_name in SPLIT_NAMES:
            rows = split_proteins[split_name]
            total_pairs = sum(len(terms) for terms in rows.values())
            covered_pairs = sum(
                len(terms.intersection(selected)) for terms in rows.values()
            )
            proteins_with_labels = len(rows)
            proteins_with_positives = sum(
                bool(terms.intersection(selected)) for terms in rows.values()
            )
            split_report[split_name] = {
                "proteins_in_split": proteins_in_split[split_name],
                "proteins_with_curated_annotations": proteins_with_labels,
                "proteins_without_aspect_label": (
                    proteins_in_split[split_name] - proteins_with_labels
                ),
                "proteins_dropped_by_min_count": proteins_with_labels - proteins_with_positives,
                "proteins_with_positives": proteins_with_positives,
                "annotation_pairs": total_pairs,
                "annotation_pairs_covered": covered_pairs,
                "annotation_pair_coverage": (
                    covered_pairs / total_pairs if total_pairs else 0.0
                ),
            }
        coverage[aspect] = {
            "aspect": ASPECT_NAMES[aspect],
            "min_count": min_count,
            "terms_kept": len(selected),
            "largest_training_term_count": max(train_counts.values(), default=0),
            "train_positive_proteins": sum(
                bool(terms.intersection(selected))
                for terms in split_proteins["train"].values()
            ),
            "splits": split_report,
        }
    return vocabularies, coverage


def _validate_distinct_paths(
    annotation_path: Path,
    split_path: Path,
    vocabulary_path: Path,
    coverage_path: Path,
    fasta_path: Path,
) -> None:
    try:
        paths = {
            "annotations": annotation_path.expanduser().resolve(),
            "split": split_path.expanduser().resolve(),
            "vocabulary": vocabulary_path.expanduser().resolve(),
            "coverage": coverage_path.expanduser().resolve(),
            "fasta": fasta_path.expanduser().resolve(),
        }
    except (RuntimeError, OSError) as exc:
        raise VocabularyError(f"could not resolve vocabulary paths: {exc}") from exc
    reverse: dict[Path, str] = {}
    for label, path in paths.items():
        if path in reverse:
            raise VocabularyError(
                f"path collision: {label} and {reverse[path]} both resolve to {path}"
            )
        reverse[path] = label


def _shared_metadata(
    split_payload: Mapping[str, object],
    *,
    verify_fasta: bool,
    min_count: int,
    split_digest: str,
    annotation_digest: str,
) -> dict[str, object]:
    """Return metadata the vocabulary and coverage artifacts must agree on."""
    return {
        "track": "A",
        "dataset": split_payload.get("dataset"),
        "evidence_policy": {
            "name": CURATED.name,
            "excluded": sorted(CURATED.excluded),
        },
        "fasta_verified": bool(verify_fasta),
        "min_count": int(min_count),
        "split_sha256": split_digest,
        "annotations_sha256": annotation_digest,
        "input_fasta": split_payload.get("input_fasta"),
        "input_fasta_sha256": split_payload.get("input_sha256"),
    }


def build_vocabulary_files(
    annotation_path: Path,
    split_path: Path,
    *,
    vocabulary_path: Path,
    coverage_path: Path,
    fasta_path: Path,
    verify_fasta: bool = True,
    min_count: int = DEFAULT_MIN_COUNT,
) -> tuple[dict[str, object], dict[str, object]]:
    """Read Track A inputs, fit vocabulary, and write provenance + coverage JSON."""
    _validate_distinct_paths(
        annotation_path, split_path, vocabulary_path, coverage_path, fasta_path
    )
    split_payload = load_split(
        split_path, fasta_path=fasta_path if verify_fasta else None
    )
    # load_split -> validate_split_payload already rejects non-Track-A payloads
    # and malformed assignments; this guard is a schema-drift backstop only.
    assignments_raw = split_payload.get("assignments")
    if not isinstance(assignments_raw, dict):
        raise VocabularyError("split payload assignments must be an object")
    assignments: dict[str, str] = {}
    for accession, item in assignments_raw.items():
        if not isinstance(item, dict):
            raise VocabularyError(f"split assignment for {accession!r} must be an object")
        split_name = item.get("split")
        if not isinstance(split_name, str):
            raise VocabularyError(f"split assignment for {accession!r} is missing a split")
        assignments[accession] = split_name

    vocabularies, coverage = build_vocabulary(
        read_annotations(annotation_path), assignments, min_count=min_count
    )
    empty_aspects = [
        aspect for aspect in sorted(VALID_ASPECTS) if not vocabularies.get(aspect)
    ]
    if empty_aspects:
        # Report in the canonical MF/BP/CC order; unknown aspects sort last.
        rank = {aspect: index for index, aspect in enumerate(ASPECT_ORDER)}
        empty_aspects.sort(key=lambda aspect: rank.get(aspect, len(ASPECT_ORDER)))
        detail = ", ".join(
            f"{ASPECT_NAMES[aspect]} (most frequent training term: "
            f"n={int(coverage[aspect]['largest_training_term_count'])})"
            for aspect in empty_aspects
        )
        raise VocabularyError(
            f"vocabulary is empty for aspect(s) {detail} at min_count={int(min_count)}"
        )
    split_digest = sha256_file(split_path)
    annotation_digest = sha256_file(annotation_path)
    shared = _shared_metadata(
        split_payload,
        verify_fasta=verify_fasta,
        min_count=min_count,
        split_digest=split_digest,
        annotation_digest=annotation_digest,
    )
    vocab_payload: dict[str, object] = {
        "schema_version": VOCABULARY_SCHEMA_VERSION,
        "track": shared["track"],
        "dataset": shared["dataset"],
        "evidence_policy": shared["evidence_policy"],
        "selection": {
            "min_count": shared["min_count"],
            "count_unit": "distinct training proteins per GO term",
            "ancestor_propagation": False,
            "fit_split": "train",
        },
        "provenance": {
            "split_file": split_path.name,
            "split_sha256": shared["split_sha256"],
            "input_fasta": shared["input_fasta"],
            "input_fasta_sha256": shared["input_fasta_sha256"],
            "platform": split_payload.get("platform"),
            "mmseqs": split_payload.get("mmseqs"),
            "annotations_file": annotation_path.name,
            "annotations_sha256": shared["annotations_sha256"],
            "fasta_verified": shared["fasta_verified"],
        },
        "aspects": {
            aspect: {
                "name": ASPECT_NAMES[aspect],
                "term_count": len(terms),
                "terms": terms,
            }
            for aspect, terms in vocabularies.items()
        },
    }
    coverage_payload: dict[str, object] = {
        "schema_version": COVERAGE_SCHEMA_VERSION,
        **shared,
        "aspects": coverage,
    }
    write_json_atomic_many({
        vocabulary_path: vocab_payload,
        coverage_path: coverage_payload,
    })
    return vocab_payload, coverage_payload
