from __future__ import annotations

import json
from pathlib import Path

import pytest

from pfpred.cli import EXPECTED, collect_counts, compare, main

MINI_COUNTS = {
    "human.proteins": 3,
    "human.residues": 12,
    "human.annotations": 3,
    "human.terms": 3,
    "human.proteins_with_labels": 2,
    "human.excluded_rows": 1,
    "human.curated.annotations": 2,
    "human.curated.proteins": 2,
    "human.curated.terms": 2,
    "human.curated.F": 1,
    "human.curated.P": 1,
    "human.curated.C": 0,
    "cafa6.train.proteins": 2,
    "cafa6.train.annotations": 3,
    "cafa6.train.F": 1,
    "cafa6.train.P": 1,
    "cafa6.train.C": 1,
    "cafa6.species": 2,
    "gt.NK": 1,
    "gt.LK": 1,
    "gt.PK": 2,
    "gt.union": 3,
    "gt.LK_int_PK": 1,
    "gt.in_train": 2,
    "cafa6.test_sequences": 2,
}


def test_collect_counts_on_fixture_tree(mini_layout: Path) -> None:
    from pfpred.paths import Layout

    assert collect_counts(Layout(mini_layout)) == MINI_COUNTS


def test_compare_accepts_identical() -> None:
    assert compare(MINI_COUNTS, MINI_COUNTS) == []


def test_compare_reports_drift_missing_and_unexpected() -> None:
    actual = {**MINI_COUNTS, "human.proteins": 4}
    del actual["human.terms"]
    actual["extra.key"] = 1
    problems = compare(actual, MINI_COUNTS)
    assert "human.proteins: expected 3, got 4" in problems
    assert "human.terms: missing" in problems
    assert "extra.key: unexpected" in problems


def test_main_no_check_prints_table(mini_layout: Path, capsys) -> None:
    assert main(["verify", "--root", str(mini_layout), "--no-check"]) == 0
    out = capsys.readouterr().out
    assert "human.proteins" in out
    assert "3" in out


def test_main_json(mini_layout: Path, capsys) -> None:
    assert main(["verify", "--root", str(mini_layout), "--json", "--no-check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == MINI_COUNTS


def test_main_flags_drift(mini_layout: Path, capsys) -> None:
    assert main(["verify", "--root", str(mini_layout)]) == 1
    err = capsys.readouterr().err
    assert "error: human.proteins: expected 20429, got 3" in err


def test_main_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        main([])


def test_expected_has_no_nested_mismatch() -> None:
    assert set(EXPECTED) >= {"human.proteins", "cafa6.train.proteins", "gt.union"}


def test_cluster_command_invokes_clustering(
    mini_layout: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from pfpred import cli
    from pfpred.paths import Layout

    captured: dict[str, object] = {}

    def fake_run_clustering(
        fasta_path: Path,
        output_path: Path,
        *,
        mmseqs_executable: str,
        seed: int,
    ) -> dict[str, object]:
        captured.update(
            fasta_path=fasta_path,
            output_path=output_path,
            mmseqs_executable=mmseqs_executable,
            seed=seed,
        )
        return {"split": {"total_proteins": 3}}

    monkeypatch.setattr(cli, "run_clustering", fake_run_clustering)

    assert main(["cluster", "--root", str(mini_layout), "--seed", "9"]) == 0
    layout = Layout(mini_layout)
    assert captured == {
        "fasta_path": layout.human_fasta,
        "output_path": layout.derived / "human_split.json",
        "mmseqs_executable": "mmseqs",
        "seed": 9,
    }
    assert "total_proteins" in capsys.readouterr().out



def test_cluster_command_reports_malformed_fasta_without_traceback(
    mini_layout: Path, capsys,
) -> None:
    from pfpred.paths import Layout

    layout = Layout(mini_layout)
    layout.human_fasta.parent.mkdir(parents=True, exist_ok=True)
    layout.human_fasta.write_text("not a FASTA record\n", encoding="utf-8")

    assert main(["cluster", "--root", str(mini_layout)]) == 1
    captured = capsys.readouterr()
    assert "clustering failed" in captured.err
    assert "Traceback" not in captured.err


def test_vocab_command_reports_build_error_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from pfpred import cli
    from pfpred.vocabulary import VocabularyError

    def fail_builder(*_args, **_kwargs):
        raise VocabularyError("fixture vocabulary failure")

    monkeypatch.setattr(cli, "build_vocabulary_files", fail_builder)
    assert main(["vocab", "--root", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "vocabulary build failed: fixture vocabulary failure" in captured.err
    assert "Traceback" not in captured.err


def _fake_vocab_payloads() -> tuple[dict[str, object], dict[str, object]]:
    vocab = {"aspects": {"F": {"term_count": 2}, "P": {"term_count": 1}}}
    coverage = {"aspects": {"F": {"terms_kept": 2}}}
    return vocab, coverage


def test_vocab_command_rejects_output_under_data_raw(
    mini_layout: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from pfpred import cli
    from pfpred.paths import Layout

    layout = Layout(mini_layout)
    output_path = layout.raw / "vocabulary.json"

    def must_not_build(*_args, **_kwargs):
        raise AssertionError("builder must not run for read-only outputs")

    monkeypatch.setattr(cli, "build_vocabulary_files", must_not_build)

    with pytest.raises(SystemExit) as excinfo:
        main(["vocab", "--root", str(mini_layout), "--output", str(output_path)])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert str(output_path.resolve()) in captured.err
    assert "is read-only" in captured.err
    assert "Traceback" not in captured.err
    assert not output_path.exists()
    assert not layout.human_vocabulary.exists()


def test_vocab_command_rejects_coverage_under_data_raw(
    mini_layout: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from pfpred import cli
    from pfpred.paths import Layout

    layout = Layout(mini_layout)
    coverage_path = layout.raw / "cafa6" / "coverage.json"

    def must_not_build(*_args, **_kwargs):
        raise AssertionError("builder must not run for read-only outputs")

    monkeypatch.setattr(cli, "build_vocabulary_files", must_not_build)

    with pytest.raises(SystemExit) as excinfo:
        main(["vocab", "--root", str(mini_layout), "--coverage", str(coverage_path)])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert str(coverage_path.resolve()) in captured.err
    assert "is read-only" in captured.err
    assert not coverage_path.exists()
    assert not layout.human_coverage.exists()


def test_vocab_command_warns_and_disables_verification_on_skip(
    mini_layout: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from pfpred import cli

    captured: dict[str, object] = {}

    def fake_builder(*args, **kwargs):
        captured.update(kwargs)
        return _fake_vocab_payloads()

    monkeypatch.setattr(cli, "build_vocabulary_files", fake_builder)

    assert main(["vocab", "--root", str(mini_layout), "--skip-fasta-check"]) == 0
    stream = capsys.readouterr()
    assert "warning: skipping FASTA digest verification" in stream.err
    assert "fasta_verified=false" in stream.err
    assert "warning:" not in stream.out
    assert "Wrote vocabulary to" in stream.out
    assert captured["verify_fasta"] is False


def test_vocab_command_forwards_keyword_arguments(
    mini_layout: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from pfpred import cli
    from pfpred.paths import Layout

    layout = Layout(mini_layout)
    captured: dict[str, object] = {}

    def fake_builder(*args, **kwargs):
        captured.update(kwargs)
        captured["positional"] = args
        return _fake_vocab_payloads()

    monkeypatch.setattr(cli, "build_vocabulary_files", fake_builder)

    assert main([
        "vocab", "--root", str(mini_layout),
        "--output", str(layout.derived / "custom_vocab.json"),
        "--coverage", str(layout.derived / "custom_coverage.json"),
        "--split", str(layout.derived / "custom_split.json"),
        "--annotations", str(layout.raw / "uniprot" / "custom.tsv.gz"),
        "--min-count", "7",
    ]) == 0
    captured_io = capsys.readouterr()
    assert "warning:" not in captured_io.err

    assert captured["positional"] == (
        (layout.raw / "uniprot" / "custom.tsv.gz").resolve(),
        (layout.derived / "custom_split.json").resolve(),
    )
    assert captured["vocabulary_path"] == (layout.derived / "custom_vocab.json").resolve()
    assert captured["coverage_path"] == (layout.derived / "custom_coverage.json").resolve()
    assert captured["fasta_path"] == layout.human_fasta
    assert captured["min_count"] == 7
    assert captured["verify_fasta"] is True


def test_vocab_cli_rejects_conflicting_fasta_options() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["vocab", "--fasta", "source.fasta.gz", "--skip-fasta-check"])
    assert excinfo.value.code == 2


def test_ensure_not_raw_resolves_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pfpred.paths import Layout, ReadOnlyOutputError, ensure_not_raw

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ReadOnlyOutputError, match="read-only"):
        ensure_not_raw(Path("data/raw/scratch.json"), raw_root=Layout(tmp_path).raw)


def test_cluster_command_rejects_output_under_data_raw(
    mini_layout: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    from pfpred import cli
    from pfpred.paths import Layout

    layout = Layout(mini_layout)
    output_path = layout.raw / "human_split.json"

    def must_not_cluster(*_args, **_kwargs):
        raise AssertionError("clustering must not run for read-only outputs")

    monkeypatch.setattr(cli, "run_clustering", must_not_cluster)

    with pytest.raises(SystemExit) as excinfo:
        main(["cluster", "--root", str(mini_layout), "--output", str(output_path)])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert str(output_path.resolve()) in captured.err
    assert "is read-only" in captured.err
    assert not output_path.exists()
