from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import pfpred.vocabulary as vocabulary_module
from pfpred.records import Annotation
from pfpred.splits import SplitError
from pfpred.vocabulary import (
    COVERAGE_SCHEMA_VERSION,
    VOCABULARY_SCHEMA_VERSION,
    VocabularyError,
    _validate_distinct_paths,
    build_vocabulary,
    build_vocabulary_files,
)

SPLIT_BLOCK_KEYS = {
    "proteins_in_split",
    "proteins_with_curated_annotations",
    "proteins_without_aspect_label",
    "proteins_dropped_by_min_count",
    "proteins_with_positives",
    "annotation_pairs",
    "annotation_pairs_covered",
    "annotation_pair_coverage",
}


def row(protein: str, term: str, aspect: str = "F", evidence: str = "IDA") -> Annotation:
    return Annotation(protein, term, aspect, evidence)


def split_payload_for(assignments: dict[str, str], fasta_path: Path) -> dict[str, object]:
    """A split payload shaped like the real artifact, for a stubbed ``load_split``."""
    return {
        "track": "A",
        "dataset": "Human Swiss-Prot 2026_04",
        "input_fasta": fasta_path.name,
        "input_sha256": "a" * 64,
        "platform": {"system": "linux", "machine": "x86_64", "python": "3.12.0"},
        "mmseqs": {
            "version": "18-fixture",
            "executable": "/nix/store/mmseqs/bin/mmseqs",
        },
        "assignments": {
            protein: {"split": split, "cluster": f"cluster-{index}"}
            for index, (protein, split) in enumerate(assignments.items())
        },
    }


def test_vocabulary_uses_distinct_training_proteins_and_separates_aspects() -> None:
    annotations = [
        row("T1", "GO:1"), row("T1", "GO:1", evidence="IMP"),
        row("T2", "GO:1"), row("T3", "GO:1"),
        row("T4", "GO:1"), row("T5", "GO:1"),
        row("T1", "GO:2"), row("T2", "GO:2"),
        row("T1", "GO:3", aspect="P"),
        row("V1", "GO:1"), row("X1", "GO:4"),
    ]
    assignments = {
        "T1": "train", "T2": "train", "T3": "train", "T4": "train",
        "T5": "train", "T6": "train", "V1": "validation", "X1": "train",
    }

    vocabularies, coverage = build_vocabulary(annotations, assignments, min_count=5)

    assert vocabularies["F"] == {"GO:1": 5}
    assert vocabularies["P"] == {}
    assert vocabularies["C"] == {}
    assert coverage["F"]["terms_kept"] == 1
    assert coverage["F"]["largest_training_term_count"] == 5
    assert coverage["F"]["splits"]["validation"]["annotation_pairs_covered"] == 1
    assert coverage["F"]["splits"]["validation"]["proteins_dropped_by_min_count"] == 0
    assert coverage["F"]["splits"]["train"]["annotation_pairs"] == 8
    assert coverage["F"]["splits"]["train"]["proteins_in_split"] == 7
    assert coverage["F"]["splits"]["train"]["proteins_without_aspect_label"] == 1
    assert coverage["F"]["splits"]["train"]["proteins_dropped_by_min_count"] == 1
    assert coverage["C"]["splits"]["train"]["annotation_pair_coverage"] == 0.0


def test_holdout_annotations_cannot_enter_vocabulary() -> None:
    annotations = [row(f"T{i}", "GO:train") for i in range(5)]
    assignments = {f"T{i}": "train" for i in range(5)}
    for i in range(5):
        annotations.append(row(f"V{i}", "GO:leak_val"))
        assignments[f"V{i}"] = "validation"
    for i in range(5):
        annotations.append(row(f"E{i}", "GO:leak_test"))
        assignments[f"E{i}"] = "test"

    vocabularies, _ = build_vocabulary(annotations, assignments, min_count=5)
    assert vocabularies["F"] == {"GO:train": 5}


def test_frequency_boundary_and_duplicate_rows_are_exact() -> None:
    annotations = [row(f"T{i}", "GO:kept") for i in range(5)]
    annotations.extend(row("T0", "GO:kept", evidence="IMP") for _ in range(3))
    annotations.extend(row(f"T{i}", "GO:dropped") for i in range(4))
    assignments = {f"T{i}": "train" for i in range(5)}

    vocabularies, _ = build_vocabulary(annotations, assignments, min_count=5)
    assert vocabularies["F"] == {"GO:kept": 5}


def test_train_positive_proteins_ignore_holdout_proteins() -> None:
    annotations = [row(f"T{i}", "GO:1") for i in range(5)]
    annotations.append(row("V1", "GO:1"))
    assignments = {f"T{i}": "train" for i in range(5)}
    assignments["V1"] = "validation"

    vocabularies, coverage = build_vocabulary(annotations, assignments, min_count=5)

    assert vocabularies["F"] == {"GO:1": 5}
    assert coverage["F"]["train_positive_proteins"] == 5
    assert coverage["F"]["splits"]["validation"]["proteins_with_positives"] == 1
    assert coverage["F"]["splits"]["validation"]["annotation_pairs_covered"] == 1


def test_annotation_pair_coverage_is_zero_when_no_pair_is_covered() -> None:
    annotations = [row(f"T{i}", "GO:rare") for i in range(2)]
    assignments = {f"T{i}": "train" for i in range(2)}

    _, coverage = build_vocabulary(annotations, assignments, min_count=5)

    block = coverage["F"]["splits"]["train"]
    assert block["annotation_pairs"] == 2
    assert block["annotation_pairs_covered"] == 0
    assert block["annotation_pair_coverage"] == 0.0


def test_curated_policy_is_applied_before_counting() -> None:
    annotations = [row(f"T{i}", "GO:1") for i in range(1, 5)]
    annotations.append(row("T5", "GO:1", evidence="IEA"))
    vocabularies, _ = build_vocabulary(
        annotations, {f"T{i}": "train" for i in range(1, 6)}, min_count=5
    )
    assert "GO:1" not in vocabularies["F"]


def test_unassigned_curated_protein_is_a_hard_error() -> None:
    annotations = [row("OUTSIDE", "GO:1")]
    with pytest.raises(VocabularyError, match=r"^1 curated annotation protein is absent"):
        build_vocabulary(annotations, {}, min_count=1)


def test_unassigned_curated_proteins_use_a_plural_message() -> None:
    annotations = [row("OUTSIDE_A", "GO:1"), row("OUTSIDE_B", "GO:1")]
    with pytest.raises(
        VocabularyError, match=r"^2 curated annotation proteins are absent"
    ):
        build_vocabulary(annotations, {}, min_count=1)


def test_unknown_split_label_is_a_hard_error() -> None:
    with pytest.raises(VocabularyError, match="unknown split names"):
        build_vocabulary(
            [row("P1", "GO:1")], {"P1": "holdout"}, min_count=1
        )


@pytest.mark.parametrize("min_count", [0, -1, True, 1.5])
def test_min_count_must_be_positive_integer(min_count: int) -> None:
    with pytest.raises(VocabularyError, match="min_count"):
        build_vocabulary([], {}, min_count=min_count)


@pytest.mark.parametrize(
    "collision", [
        "annotations_split", "annotations_fasta", "annotations_vocabulary", "annotations_coverage",
        "split_fasta", "split_vocabulary", "split_coverage",
        "fasta_vocabulary", "fasta_coverage", "vocabulary_coverage",
    ]
)
def test_all_input_and_output_path_collisions_are_rejected(
    tmp_path: Path, collision: str,
) -> None:
    paths = {
        "annotations": tmp_path / "annotations.tsv.gz",
        "split": tmp_path / "split.json",
        "fasta": tmp_path / "human.fasta.gz",
        "vocabulary": tmp_path / "vocab.json",
        "coverage": tmp_path / "coverage.json",
    }
    first, second = collision.split("_", maxsplit=1)
    paths[second] = paths[first]
    with pytest.raises(VocabularyError, match="path collision"):
        _validate_distinct_paths(
            paths["annotations"], paths["split"], paths["vocabulary"], paths["coverage"],
            paths["fasta"],
        )


def test_path_resolution_failures_are_vocabulary_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_resolve = Path.resolve

    def flaky_resolve(self: Path, *args: object, **kwargs: object) -> Path:
        if self.name == "split.json":
            raise RuntimeError("Symlink loop from 'split.json'")
        return original_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", flaky_resolve)
    with pytest.raises(VocabularyError, match="could not resolve vocabulary paths"):
        _validate_distinct_paths(
            tmp_path / "annotations.tsv.gz", tmp_path / "split.json",
            tmp_path / "vocab.json", tmp_path / "coverage.json",
            tmp_path / "human.fasta.gz",
        )


def test_build_vocabulary_files_rejects_output_overwriting_fasta(
    tmp_path: Path,
) -> None:
    annotations_path = tmp_path / "annotations.tsv.gz"
    split_path = tmp_path / "human_split.json"
    fasta_path = tmp_path / "human.fasta.gz"
    coverage_path = tmp_path / "coverage.json"
    fasta_path.write_bytes(b"original raw FASTA")
    for path in (annotations_path, split_path):
        path.write_bytes(b"fixture")

    with pytest.raises(VocabularyError, match="path collision"):
        build_vocabulary_files(
            annotations_path, split_path,
            vocabulary_path=fasta_path, coverage_path=coverage_path,
            fasta_path=fasta_path, verify_fasta=False,
        )

    assert fasta_path.read_bytes() == b"original raw FASTA"


def test_unknown_annotation_aspect_raises_vocabulary_error() -> None:
    with pytest.raises(VocabularyError, match="unknown aspect"):
        build_vocabulary([row("P1", "GO:1", aspect="X")], {"P1": "train"}, min_count=1)


def test_build_vocabulary_files_writes_outputs_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    annotations_path = tmp_path / "annotations.tsv.gz"
    split_path = tmp_path / "human_split.json"
    fasta_path = tmp_path / "human.fasta.gz"
    vocabulary_path = tmp_path / "human_vocabulary.json"
    coverage_path = tmp_path / "human_coverage.json"
    for path in (annotations_path, split_path, fasta_path):
        path.write_bytes(b"fixture")

    assignments = {f"P{i}": "train" for i in range(5)}
    split_payload = split_payload_for(assignments, fasta_path)
    rows = [
        row(f"P{i}", term, aspect)
        for aspect, term in (("F", "GO:F"), ("P", "GO:P"), ("C", "GO:C"))
        for i in range(5)
    ]
    # Distinct digest per file so a swapped digest is detectable.
    digests = {annotations_path.name: "1" * 64, split_path.name: "2" * 64}
    monkeypatch.setattr(vocabulary_module, "load_split", lambda *_a, **_k: split_payload)
    monkeypatch.setattr(vocabulary_module, "read_annotations", lambda _path: iter(rows))
    monkeypatch.setattr(
        vocabulary_module, "sha256_file", lambda path: digests[path.name]
    )

    vocab_payload, coverage_payload = build_vocabulary_files(
        annotations_path, split_path,
        vocabulary_path=vocabulary_path, coverage_path=coverage_path,
        fasta_path=fasta_path, min_count=5,
    )

    assert set(vocab_payload) == {
        "schema_version", "track", "dataset", "evidence_policy", "selection",
        "provenance", "aspects",
    }
    assert vocab_payload["schema_version"] == VOCABULARY_SCHEMA_VERSION == 2
    assert vocab_payload["track"] == "A"
    assert vocab_payload["dataset"] == "Human Swiss-Prot 2026_04"
    assert vocab_payload["evidence_policy"] == {
        "name": "curated",
        "excluded": ["IEA", "ND", "NR"],
    }
    assert vocab_payload["selection"] == {
        "min_count": 5,
        "count_unit": "distinct training proteins per GO term",
        "ancestor_propagation": False,
        "fit_split": "train",
    }
    provenance = vocab_payload["provenance"]
    assert set(provenance) == {
        "split_file", "split_sha256", "input_fasta", "input_fasta_sha256",
        "platform", "mmseqs", "annotations_file", "annotations_sha256",
        "fasta_verified",
    }
    assert provenance["split_file"] == split_path.name
    assert provenance["split_sha256"] == "2" * 64
    assert provenance["input_fasta"] == fasta_path.name
    assert provenance["input_fasta_sha256"] == "a" * 64
    assert provenance["platform"] == {
        "system": "linux", "machine": "x86_64", "python": "3.12.0",
    }
    assert provenance["mmseqs"] == {
        "version": "18-fixture", "executable": "/nix/store/mmseqs/bin/mmseqs",
    }
    assert provenance["annotations_file"] == annotations_path.name
    assert provenance["annotations_sha256"] == "1" * 64
    assert provenance["fasta_verified"] is True
    assert set(vocab_payload["aspects"]) == {"F", "P", "C"}
    assert {key: item["name"] for key, item in vocab_payload["aspects"].items()} == {
        "F": "MF", "P": "BP", "C": "CC",
    }
    assert vocab_payload["aspects"]["F"] == {
        "name": "MF", "term_count": 1, "terms": {"GO:F": 5},
    }

    assert set(coverage_payload) == {
        "schema_version", "track", "dataset", "evidence_policy", "fasta_verified",
        "min_count", "split_sha256", "annotations_sha256", "input_fasta",
        "input_fasta_sha256", "aspects",
    }
    assert coverage_payload["schema_version"] == COVERAGE_SCHEMA_VERSION == 4
    assert coverage_payload["track"] == "A"
    assert coverage_payload["dataset"] == "Human Swiss-Prot 2026_04"
    assert coverage_payload["evidence_policy"] == {
        "name": "curated",
        "excluded": ["IEA", "ND", "NR"],
    }
    assert coverage_payload["fasta_verified"] is True
    assert coverage_payload["min_count"] == 5
    assert coverage_payload["split_sha256"] == "2" * 64
    assert coverage_payload["annotations_sha256"] == "1" * 64
    assert coverage_payload["input_fasta"] == fasta_path.name
    assert coverage_payload["input_fasta_sha256"] == "a" * 64
    for key in ("track", "dataset", "evidence_policy"):
        assert coverage_payload[key] == vocab_payload[key]
    assert coverage_payload["fasta_verified"] == provenance["fasta_verified"]
    assert coverage_payload["min_count"] == vocab_payload["selection"]["min_count"]
    assert coverage_payload["split_sha256"] == provenance["split_sha256"]
    assert coverage_payload["annotations_sha256"] == provenance["annotations_sha256"]
    assert coverage_payload["input_fasta"] == provenance["input_fasta"]
    assert coverage_payload["input_fasta_sha256"] == provenance["input_fasta_sha256"]
    assert set(coverage_payload["aspects"]) == {"F", "P", "C"}
    f_coverage = coverage_payload["aspects"]["F"]
    assert set(f_coverage) == {
        "aspect", "min_count", "terms_kept", "largest_training_term_count",
        "train_positive_proteins", "splits",
    }
    assert f_coverage["aspect"] == "MF"
    assert f_coverage["min_count"] == 5
    assert f_coverage["terms_kept"] == 1
    assert f_coverage["largest_training_term_count"] == 5
    assert f_coverage["train_positive_proteins"] == 5
    assert set(f_coverage["splits"]) == {"train", "validation", "test"}
    for block in f_coverage["splits"].values():
        assert set(block) == SPLIT_BLOCK_KEYS
    assert f_coverage["splits"]["train"]["proteins_in_split"] == 5
    assert f_coverage["splits"]["validation"]["proteins_in_split"] == 0

    assert json.loads(vocabulary_path.read_text(encoding="utf-8")) == vocab_payload
    assert json.loads(coverage_path.read_text(encoding="utf-8")) == coverage_payload


@pytest.mark.parametrize("verify_fasta", [True, False])
def test_build_vocabulary_files_controls_fasta_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verify_fasta: bool,
) -> None:
    annotations_path = tmp_path / "annotations.tsv.gz"
    split_path = tmp_path / "human_split.json"
    fasta_path = tmp_path / "human.fasta.gz"
    vocabulary_path = tmp_path / "vocabulary.json"
    coverage_path = tmp_path / "coverage.json"
    for path in (annotations_path, split_path, fasta_path):
        path.write_bytes(b"fixture")

    assignments = {f"P{i}": "train" for i in range(5)}
    split_payload = split_payload_for(assignments, fasta_path)
    rows = [
        row(f"P{i}", term, aspect)
        for aspect, term in (("F", "GO:F"), ("P", "GO:P"), ("C", "GO:C"))
        for i in range(5)
    ]
    captured: dict[str, object] = {}

    def fake_load_split(
        _path: Path, *, fasta_path: Path | None,
    ) -> dict[str, object]:
        captured["fasta_path"] = fasta_path
        return split_payload

    monkeypatch.setattr(vocabulary_module, "load_split", fake_load_split)
    monkeypatch.setattr(vocabulary_module, "read_annotations", lambda _path: iter(rows))
    monkeypatch.setattr(vocabulary_module, "sha256_file", lambda _path: "0" * 64)

    vocab_payload, coverage_payload = build_vocabulary_files(
        annotations_path, split_path,
        vocabulary_path=vocabulary_path, coverage_path=coverage_path,
        fasta_path=fasta_path, verify_fasta=verify_fasta,
    )

    assert captured["fasta_path"] == (fasta_path if verify_fasta else None)
    assert vocab_payload["provenance"]["fasta_verified"] is verify_fasta
    assert coverage_payload["fasta_verified"] is verify_fasta


@pytest.mark.parametrize(
    ("assignments", "message"),
    [
        (["P1"], "assignments must be an object"),
        ({"P1": "train"}, "split assignment for 'P1' must be an object"),
        ({"P1": {}}, "split assignment for 'P1' is missing a split"),
    ],
)
def test_build_vocabulary_files_rejects_malformed_assignments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    assignments: object, message: str,
) -> None:
    paths = [tmp_path / name for name in (
        "annotations.tsv.gz", "split.json", "fasta.gz", "vocabulary.json", "coverage.json",
    )]
    monkeypatch.setattr(
        vocabulary_module, "load_split",
        lambda *_args, **_kwargs: {"track": "A", "assignments": assignments},
    )

    with pytest.raises(VocabularyError, match=re.escape(message)):
        build_vocabulary_files(
            paths[0], paths[1],
            vocabulary_path=paths[3], coverage_path=paths[4],
            fasta_path=paths[2], verify_fasta=False,
        )


def test_build_vocabulary_files_rejects_empty_aspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    annotations_path = tmp_path / "annotations.tsv.gz"
    split_path = tmp_path / "human_split.json"
    fasta_path = tmp_path / "human.fasta.gz"
    vocabulary_path = tmp_path / "vocabulary.json"
    coverage_path = tmp_path / "coverage.json"
    for path in (annotations_path, split_path, fasta_path):
        path.write_bytes(b"fixture")
    split_payload = {
        "track": "A",
        "assignments": {
            f"P{i}": {"split": "train"} for i in range(5)
        },
    }
    rows = [row(f"P{i}", "GO:F") for i in range(5)]
    monkeypatch.setattr(
        vocabulary_module, "load_split", lambda *_args, **_kwargs: split_payload
    )
    monkeypatch.setattr(vocabulary_module, "read_annotations", lambda _path: iter(rows))

    with pytest.raises(
        VocabularyError,
        match=re.escape(
            "vocabulary is empty for aspect(s) BP (most frequent training term: n=0), "
            "CC (most frequent training term: n=0) at min_count=5"
        ),
    ):
        build_vocabulary_files(
            annotations_path, split_path,
            vocabulary_path=vocabulary_path, coverage_path=coverage_path,
            fasta_path=fasta_path, min_count=5,
        )
    assert not vocabulary_path.exists()
    assert not coverage_path.exists()


def test_empty_aspect_message_uses_aspect_order_and_min_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    annotations_path = tmp_path / "annotations.tsv.gz"
    split_path = tmp_path / "human_split.json"
    fasta_path = tmp_path / "human.fasta.gz"
    vocabulary_path = tmp_path / "vocabulary.json"
    coverage_path = tmp_path / "coverage.json"
    for path in (annotations_path, split_path, fasta_path):
        path.write_bytes(b"fixture")
    split_payload = {
        "track": "A",
        "assignments": {
            f"P{i}": {"split": "train"} for i in range(5)
        },
    }
    rows = [row(f"P{i}", "GO:F") for i in range(5)]
    monkeypatch.setattr(
        vocabulary_module, "load_split", lambda *_args, **_kwargs: split_payload
    )
    monkeypatch.setattr(vocabulary_module, "read_annotations", lambda _path: iter(rows))

    with pytest.raises(
        VocabularyError,
        match=re.escape(
            "vocabulary is empty for aspect(s) MF (most frequent training term: n=5), "
            "BP (most frequent training term: n=0), "
            "CC (most frequent training term: n=0) at min_count=6"
        ),
    ):
        build_vocabulary_files(
            annotations_path, split_path,
            vocabulary_path=vocabulary_path, coverage_path=coverage_path,
            fasta_path=fasta_path, min_count=6,
        )
    assert not vocabulary_path.exists()
    assert not coverage_path.exists()


def test_vocab_cli_passes_layout_fasta_to_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from pfpred import cli

    captured: dict[str, object] = {}

    def fake_builder(
        annotation_path: Path,
        split_path: Path,
        *,
        vocabulary_path: Path,
        coverage_path: Path,
        fasta_path: Path,
        verify_fasta: bool,
        min_count: int,
    ) -> tuple[dict[str, object], dict[str, object]]:
        captured.update({
            "annotation": annotation_path,
            "split": split_path,
            "vocabulary": vocabulary_path,
            "coverage": coverage_path,
            "fasta": fasta_path,
            "verify_fasta": verify_fasta,
            "min_count": min_count,
        })
        return (
            {"aspects": {aspect: {"term_count": 1} for aspect in ("F", "P", "C")}},
            {"aspects": {}},
        )

    monkeypatch.setattr(cli, "build_vocabulary_files", fake_builder)
    assert cli.main(["vocab", "--root", str(tmp_path)]) == 0
    assert captured["fasta"] == tmp_path / "data/raw/uniprot/human_proteins_2026_04.fasta.gz"
    assert captured["min_count"] == 5
    assert "Wrote vocabulary" in capsys.readouterr().out


@pytest.mark.parametrize("skip_check", [False, True])
def test_vocab_cli_supports_custom_fasta_or_explicit_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    skip_check: bool,
) -> None:
    from pfpred import cli

    custom_fasta = tmp_path / "alternate.fasta.gz"
    captured: dict[str, object] = {}

    def fake_builder(*_args, fasta_path: Path, verify_fasta: bool, **_kwargs):
        captured["fasta_path"] = fasta_path
        captured["verify_fasta"] = verify_fasta
        return (
            {"aspects": {aspect: {"term_count": 1} for aspect in ("F", "P", "C")}},
            {"aspects": {}},
        )

    monkeypatch.setattr(cli, "build_vocabulary_files", fake_builder)
    args = ["vocab", "--root", str(tmp_path)]
    if skip_check:
        args.append("--skip-fasta-check")
    else:
        args.extend(["--fasta", str(custom_fasta)])

    assert cli.main(args) == 0
    expected_fasta = (
        (tmp_path / "data/raw/uniprot/human_proteins_2026_04.fasta.gz").resolve()
        if skip_check
        else custom_fasta.resolve()
    )
    assert captured["fasta_path"] == expected_fasta
    assert captured["verify_fasta"] is not skip_check


def test_numpy_integer_min_count_is_supported() -> None:
    import numpy as np

    annotations = [row(f"T{i}", "GO:1") for i in range(5)]
    vocabularies, _ = build_vocabulary(
        annotations, {f"T{i}": "train" for i in range(5)}, min_count=np.int64(5)
    )
    assert vocabularies["F"] == {"GO:1": 5}


def test_build_vocabulary_files_records_non_default_min_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    annotations_path = tmp_path / "annotations.tsv.gz"
    split_path = tmp_path / "human_split.json"
    fasta_path = tmp_path / "human.fasta.gz"
    vocabulary_path = tmp_path / "vocabulary.json"
    coverage_path = tmp_path / "coverage.json"
    for path in (annotations_path, split_path, fasta_path):
        path.write_bytes(b"fixture")

    assignments = {f"P{i}": "train" for i in range(5)}
    split_payload = split_payload_for(assignments, fasta_path)
    rows = [
        row(f"P{i}", term, aspect)
        for aspect, term in (("F", "GO:F"), ("P", "GO:P"), ("C", "GO:C"))
        for i in range(5)
    ]
    monkeypatch.setattr(vocabulary_module, "load_split", lambda *_a, **_k: split_payload)
    monkeypatch.setattr(vocabulary_module, "read_annotations", lambda _path: iter(rows))
    monkeypatch.setattr(vocabulary_module, "sha256_file", lambda _path: "b" * 64)

    vocab_payload, coverage_payload = build_vocabulary_files(
        annotations_path, split_path,
        vocabulary_path=vocabulary_path, coverage_path=coverage_path,
        fasta_path=fasta_path, min_count=1,
    )

    assert vocab_payload["selection"]["min_count"] == 1
    assert coverage_payload["min_count"] == 1


def test_build_vocabulary_files_rejects_non_track_a_split_from_real_loader(
    tmp_path: Path,
) -> None:
    annotations_path = tmp_path / "annotations.tsv.gz"
    split_path = tmp_path / "human_split.json"
    fasta_path = tmp_path / "human.fasta.gz"
    vocabulary_path = tmp_path / "vocabulary.json"
    coverage_path = tmp_path / "coverage.json"
    for path in (annotations_path, split_path, fasta_path):
        path.write_bytes(b"fixture")
    split_path.write_text(
        json.dumps({"schema_version": 3, "track": "B"}), encoding="utf-8"
    )

    with pytest.raises(SplitError, match="track"):
        build_vocabulary_files(
            annotations_path, split_path,
            vocabulary_path=vocabulary_path, coverage_path=coverage_path,
            fasta_path=fasta_path, verify_fasta=False,
        )
