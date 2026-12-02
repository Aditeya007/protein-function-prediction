# ROADMAP.md — Milestones, Locked Decisions, Measured Facts

> Durable phase-level view. Last updated: 2026-11-29.
> Branch: `main` (orphan, fresh history). `archive` is the previous attempt and
> is reference only.
> `PLAN.md` is an optional local (untracked) commit-level checklist; `AGENTS.md`
> holds operating rules.

---

## Status at a glance

| Phase | Scope | Status |
|---|---|---|
| 0 | Foundation: docs, environment, raw data | **Complete (2026-11-24)** |
| 1 | Data adapters: human Swiss-Prot, CAFA6, evidence policy | **Complete (2026-11-25)** |
| 2 | Splits and vocabulary: clusters, vocab | **Complete (2026-11-28)** |
| 3 | ESM-2 embeddings: protocol, cache, Colab T4 | **Active** |
| 4 | Track A baseline: LR + kNN, MF, micro/macro F1 | Not started |
| 5 | Track B: full CAFA6, cafaeval, NK/LK/PK | Not started |
| 6 | Extensions: MLP, BP/CC, ProtT5, hand-crafted, fine-tuning | Not started |

---

## Phase 0 — Foundation (complete, 2026-11-24)

- [x] Orphan `main` branch with fresh history.
- [x] `AGENTS.md`, `ROADMAP.md`, `README.md` (plus a local, untracked
      `PLAN.md`).
- [x] `pyproject.toml`, `flake.nix`, `.envrc`, `.gitignore`.
- [x] Place raw data in `data/raw/` (~302 MiB, gitignored and untracked):
      REST-derived UniProt files (7.4 MiB) + full CAFA6 bundle (295 MiB).
- [x] `direnv allow`/`nix develop` + `uv sync` succeeds; `numpy`, `sklearn`,
      `cafaeval` import.
- [x] Dev tooling: pytest 9.2.0, ruff 0.17.6.
- [x] Environment: Python 3.12.16, uv 0.11.21, numpy 2.5.5, scipy 1.18.1,
      scikit-learn 1.9.1, pandas 3.1.1, cafaeval 1.3.0; `uv.lock` tracked.
- [x] Raw counts verified: 20,429 proteins, 243,091 annotations; CAFA6 82,404
      train proteins / 537,027 annotations / 8,023 GT.

Acceptance met: `uv sync` works from a clean checkout, raw files match the
documented counts, and no code from the old branch is present. Phase 1 followed
with `build: make pfpred an installable package`.

---

## Phase 1 — Data adapters (complete, 2026-11-25)

- [x] `pfpred` packaged with hatchling; `pfpred` console script.
- [x] `records.py`: `Protein`, `Annotation`, `DataFormatError`, aspect validation.
- [x] `paths.py`: `Layout` with `PFP_ROOT` override, data paths, `sha256_file`.
- [x] `io.py`: gzip-aware text open, TSV rows, header validation.
- [x] `uniprot.py`: streaming human FASTA, annotation TSV, per-aspect label loading.
- [x] `labels.py`: `curated` evidence policy, grouping, summary statistics.
- [x] `cafa6.py`: CAFA6 train terms, headerless taxonomy, ground truth, sequences.
- [x] `cli.py`: `pfpred verify` checks the 25 raw-data counts and exits 1 on drift.
- [x] Tests: 113 tests on tiny fixtures; no network, no full-data reads.

Acceptance met: `pfpred verify` reports 20,429 proteins and 243,091 annotations;
the `curated` policy keeps 216,272 annotations over 18,630 proteins and 16,442
terms; CAFA6 train 82,404 proteins / 537,027 annotations; ground truth 8,023
(NK 749 / LK 485 / PK 6,951; 162 in both LK and PK). No full flat file is read.

---

## Phase 2 — Splits and vocabulary (complete, 2026-11-28)

### Task A — MMseqs2 clustering and protein splits

- [x] `pfpred cluster` command and `src/pfpred/splits.py` implementation.
- [x] MMseqs2 `easy-cluster`: 30% minimum identity, 80% bidirectional coverage;
      clustering semantics are explicit and recorded.
- [x] Validate that every FASTA accession appears exactly once in cluster output.
- [x] Deterministic, insertion-order-independent largest-cluster-first assignment;
      keep each cluster indivisible.
- [x] Record FASTA SHA-256, MMseqs2 version/parameters, seed, protein counts,
      cluster counts, and per-protein assignments in JSON.
- [x] Synthetic tests for TSV parsing, malformed/duplicate/missing members,
      deterministic assignment, and cluster integrity.
- [x] Re-run clustering with explicit MMseqs2 semantics and iterative
      validation/test-versus-train homology repair: 3 rounds; 509 holdout query
      proteins hit train across those rounds; 155 clusters / 689 proteins moved
      to train.
- [x] Confirm `leak_check.hits == 0` at the recorded settings (min seq id 0.30,
      coverage 0.80, `--cov-mode 0`, sensitivity 5.0, max-seqs 1000) and record
      the measured counts: train 17,032 proteins / 11,093 clusters, validation
      1,718 / 1,284, test 1,679 / 1,292 (83.37% / 8.41% / 8.22%).
- [x] Verify JSON integrity, no cross-split clusters, and no empty splits
      (schema 3, `human_split.json`).
- [x] Runtime validation on Linux x86_64 in the Nix dev shell (MMseqs2 18-8cc5c,
      86 s): `pfpred verify`, `pytest` (113 tests then; 170 at Phase 2 close),
      `ruff check .`.

**Reproducibility.** The artifact is the local contract for this run: it embeds
per-protein cluster assignments, counts, probe results, the platform (`linux`,
x86_64, Python 3.12.16), the MMseqs2 executable and version, and parameters.
Schema 3 requires the provenance fields (platform, Python version, non-empty
`mmseqs.version` and `mmseqs.workflow` = "easy-cluster", executable, 64-character
lowercase-hex input digest), the run identity fields (`track` = "A", non-empty
`dataset` and `input_fasta` strings), the pinned clustering/probe parameters,
and a complete `leak_check` block (`hits` = 0, repair rounds, cross-check and
strict-probe summaries) with matching assignment counts; artifacts missing them
are rejected. It is gitignored, so it cannot be
retrieved from the repository and must be regenerated with `pfpred cluster` on
the recorded build. A rerun on the same machine and build is bit-identical;
other builds differ (a different MMseqs2 build produced 13,677 clusters and
slightly different counts). Quote split numbers with the artifact hash and
platform. This build: executable
`/nix/store/r191gmcpvlj7r4488bambm7f39wfm7ax-mmseqs2-18-8cc5c/bin/mmseqs`,
schema 3, 1,504,137 bytes, SHA-256
`d5ef27980bc100f82e1257de1da9781275c9c32ab047432cdf985fa52a81b6c3`.

### Task B — Train-only vocabulary

- [x] `pfpred vocab` command and train-only vocabulary generation.
- [x] Separate MF/BP/CC vocabularies from curated UniProt annotations; no ancestor propagation.
- [x] Minimum of five distinct training proteins per term; reject empty aspect vocabularies.
- [x] Verify split FASTA digest and preserve split/MMseqs provenance in vocabulary JSON.
- [x] Regression tests prove holdout labels cannot enter vocabulary selection.
- [x] Artifact, CLI error, aspect validation, and output-path collision tests.
- [x] Re-run `pytest` (170 tests) and `ruff check .` (clean) on Linux x86_64.
- [x] Post-review hardening: shared read-only guard (exit 2), malformed-assignment
      errors, duplicate-destination rejection, and coverage schema 4 carrying the
      FASTA identity (`pytest`, 177 tests).

**Measured vocabulary (min_count = 5).** 5,543 terms retained: MF 1,214;
BP 3,519; CC 810. Annotation-pair coverage — MF: train 86.51%, validation
79.53%, test 82.64%; BP: 85.71%, 81.34%, 81.56%; CC: 96.72%, 95.17%,
95.41%. Generated from split SHA-256
`d5ef27980bc100f82e1257de1da9781275c9c32ab047432cdf985fa52a81b6c3`
on Linux x86_64 with MMseqs2 18-8cc5c. The vocabulary artifact is schema 2 and
the coverage artifact schema 4 (it records the FASTA name and digest, so it can
be tied to a FASTA on its own); outputs are gitignored under `data/derived`.

Acceptance met: split JSON + vocabulary JSON + coverage report; no validation
or test protein contributes to vocabulary selection; every retained term meets
the five-training-protein threshold. Phase 2 is complete.

---

## Phase 3 — ESM-2 embeddings

- [x] CPU implementation and synthetic CLI-to-cache recovery tests, including
      checksums, accession order, interruption, resume, reuse and shard repair.
- [x] Read-only residue preflight and notebook FASTA checksum gate; human input
      preflight: 20,429 records, no unsupported residues.
- [x] Complete human cache reported from Colab T4 and validated read-only
      (the manifest does not record GPU model or driver):
      20,429 × 1,280 FP16; matrix 52,298,368 bytes; SHA-256
      `0322420ad27dc7622efc69de7636af77f5a0a801e163966c2b0bb32d32b649ce`.
- [ ] Independently verify deterministic fresh inference on Colab T4; reuse and
      cache validation do not establish bitwise reproducibility.

The delivered cache is `data/derived/track_a/esm2/488ba343753ef122f8f3018107343b4f7a3268d02341c6e80f3a61cd99cdc443`;
see `docs/embedding_workflow.md` for its source digest and validation command.

- `Embedder` protocol + ESM-2 650M implementation; mean-pool, truncate 1024.
- Cache key: model id + revision + FASTA SHA-256 + pooling + max length.
- Colab T4 notebook: mount Drive, upload bundle, fp16, sharded/resumable.
- Tests: cache round-trip with a tiny fake embedder; the key changes when the
  configuration changes.

Acceptance: embeddings for all 20,429 human proteins; deterministic rerun; cache
documented; Track B embedding plan sized (82,404 + 8,023 sequences).

---

## Phase 4 — Track A baseline

- Logistic regression (binary relevance) and cosine kNN on ESM-2 features.
- MF first; validation-tuned threshold; test micro/macro P/R/F1.
- `artifacts/runs/<run_id>/` with config snapshot, metrics JSON, provenance.
- Tests: metric on toy predictions; no test leakage.

Acceptance: MF run completes end to end; metrics JSON records micro/macro P/R/F1,
threshold, coverage, and vocabulary size; Track A is labelled internal and
non-CAFA.

---

## Phase 5 — Track B (full CAFA6)

- Train on CAFA6 t0 labels (82,404); predict the 8,023 ground-truth proteins.
- Prediction writer in CAFA format; `cafaeval` with the frozen graph + IA.
- PK uses `-known`; NK/LK as provided; per-aspect reporting.
- Tests: writer format; cafaeval wrapper on toy data.

Acceptance: reproducible cafaeval run for NK/LK/PK with the frozen
`go-basic.obo` and `IA.tsv`, outputs stored under `artifacts/runs/`; protocol
flags recorded.

---

## Phase 6 — Extensions (after Phases 4–5)

- MLP (1–2 layers, BCE, early stopping).
- BP and CC aspects.
- ProtT5 and hand-crafted feature arms behind the same `Embedder` protocol.
- IA-weighted F-max for Track A (requires a graph/IA decision).
- Ancestor-propagated training labels (ablation).
- ESM-2 LoRA fine-tuning on Colab.
- Sequence-similarity kNN with MMseqs2 (homology baseline).
- PPI / external-knowledge track (explicitly out of scope until then).

---

## Locked decisions

| Decision | Choice |
|---|---|
| Branch | Orphan `main`, fresh history; `archive` holds the previous attempt |
| Environment | Nix flake + direnv; uv for Python dependencies |
| Data layout | `data/raw` read-only, `data/derived`, `artifacts/runs` |
| Track A universe | Human Swiss-Prot 2026_04, taxid 9606 |
| Track A labels | UniProt `DR GO`, evidence policy `curated` (no IEA/ND/NR) |
| Track A split | MMseqs2 `easy-cluster`, 30% identity, 80% coverage (`-c 0.80 --cov-mode 0`) |
| Track A split ratios | 80/10/10 target before repair; realized 83.37/8.41/8.22 in artifact |
| Track A leakage | Holdout-vs-train repair to 0 hits at s=5.0; probes recorded |
| Track A metric | Micro/macro P/R/F1; no IA/OBO in v1 |
| Track B universe | Full CAFA6: 82,404 train, 8,023 GT, 1,381 species |
| Track B labels | CAFA6 `train_terms.tsv` (t0) only |
| Track B metric | `cafaeval` IA F-max; NK/LK/PK; PK `-known` |
| GO graph/IA | CAFA6 frozen `go-basic.obo` + `IA.tsv` (Track B) |
| Propagation | Raw training labels; evaluate with `-prop fill` |
| Track A vocabulary | Per-aspect; curated; >=5 distinct training proteins/term; no propagation |
| Aspects | Per-aspect runs; MF first |
| Features | ESM-2 650M frozen, mean-pool, truncate 1024 |
| Models | Logistic regression + cosine kNN; MLP next |
| Embedding compute | Colab T4, fp16, sharded |
| Notebooks | Only `notebooks/colab_embed.ipynb` |
| Downloads | None; raw data copied manually |

---

## Measured facts

| Quantity | Value | How measured |
|---|---|---|
| Human Swiss-Prot 2026_04 | 20,429 proteins; 11,417,710 residues; mean 559 aa; max 34,350 | FASTA |
| CAFA6 train | 82,404 proteins; 537,027 annotations; 1,381 species | `train_terms.tsv` |
| CAFA6 ground truth | 8,023 proteins: NK 749, LK 485, PK 6,951; 162 shared | GT TSVs |
| GT proteins in CAFA6 t0 train | 7,219 of 8,023 | ID intersection |
| GT proteins in Swiss-Prot 2026_04 | all 8,023; 2,232 are human | ID intersection |
| Human annotations (all evidence) | 243,091 over 17,317 terms; 19,375 proteins | REST txt stream |
| Human annotations (`curated`) | 216,272 over 18,630 proteins; 16,442 terms | evidence filter |
| Human aspects (`curated`) | F 46,519 / P 96,961 / C 72,792 | evidence filter |
| Human terms absent from frozen graph | 72 terms; 141 annotations (0.06%) | OBO vs annotations |
| Raw data on disk (gitignored) | 7.4 MiB UniProt + 295 MiB CAFA6 | `du -sh` |
| Verification | `uv run pfpred verify` checks 25 counts in ~5 s | exit 0 |
| Track A train split | 17,032 proteins; 11,093 clusters; max 401, mean 1.54 | `pfpred cluster` |
| Track A validation split | 1,718 proteins; 1,284 clusters; max 19, mean 1.34 | `pfpred cluster` |
| Track A test split | 1,679 proteins; 1,292 clusters; max 24, mean 1.30 | `pfpred cluster` |
| Track A split totals | 20,429 proteins; 13,669 clusters; 83.37/8.41/8.22% | split artifact |
| Track A leakage gate | 0 hits after 3 repair rounds | 30%/80%, s=5.0 |
| Track A repair hits | 509 holdout query proteins hit train across 3 rounds | leak check |
| Track A repair volume | 155 clusters / 689 proteins moved to train | split artifact |
| Cross-check | val→test ≥8 proteins, max id 0.604; test→val ≥6, max id 0.75 | s=5.0; ≤1000 hits |
| Strict probe | val→train ≥5, max id 0.438; test→train ≥9, max 0.591 | s=7.5, capped at 1000 |
| Split artifact | schema 3; 1,504,137 B; linux x86_64 | `d5ef2798…a81b6c3` |

---

## Why the frozen IA/graph

- `cafaeval` needs `-ia` for IA-weighted F-max; without it only unweighted F
  is produced.
- IA is tied to a specific OBO release. The only official pair available is
  CAFA6's 2025-06 `go-basic.obo` + `IA.tsv`.
- No official IA exists for "GO as of UniProt 2026_04".
- Track A v1 does not use IA or the graph.
- If Track A later gains IA F-max, using the frozen pair costs 72 of 17,317
  human terms and 141 of 243,091 annotations (0.06%); otherwise compute IA from
  the training labels (`IA(t) = -log2 P(t | parents)`, roughly 150 lines with
  `obonet`).

---

## Known limitations

- Track A uses contemporary labels and a clustered holdout; it is not a temporal
  or CAFA benchmark.
- Clustering membership alone does not prove pairwise separation: qualifying
  homologous pairs can remain in different clusters. The benchmark therefore
  runs a separate validation/test-versus-train search at the same 30%/80%
  thresholds and moves offending whole clusters into train; final split ratios
  may differ from 80/10/10.
- Track B is the CAFA-comparable number, but PK scores only post-t0 terms and
  NK/LK are smaller.
- The frozen graph drops 0.06% of human annotations (no effect on Track A v1).
- ESM-2 is frozen; no fine-tuning in v1.
- Colab sessions are ephemeral; sharding is mandatory.
