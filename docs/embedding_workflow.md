# Track A ESM-2 extraction

Use `notebooks/colab_embed.ipynb` with a Colab T4 runtime. Clone the repository
separately from the manually transferred `data/raw/uniprot` FASTA on Drive.
Set the repository, FASTA and cache paths in the notebook. The repository
requires Python 3.12 or newer and the locked `embed` extra. The delivered cache
records a Colab T4 extraction; verify the runtime before further extraction.
The notebook pins uv 0.13.7, verified locally on Windows; the roadmap's
uv 0.11.21 is the historical Phase 0 environment, not a claim about this pin.

The notebook checks the FASTA against the SHA-256 in `docs/data_sources.md`
and runs the read-only `pfpred preflight --fasta /path/to/input.fasta.gz` before
smoke and full extraction. It reports unsupported residues by accession and
checks whole sequences, including beyond the 1024-residue truncation. It never
substitutes residues.

Run the eight-record smoke test first. It verifies checksums, accession order,
FP16 shape and finite values, then invokes the command again to check reuse.
Smoke inputs and cache are separate from the full cache. The model cache and
outputs reside on Drive. Only explicitly enable the full-run notebook cell
after the smoke test succeeds. An equivalent full-run command is:

```bash
uv run --no-sync pfpred embed --fasta /path/on/drive/human_proteins_2026_04.fasta.gz --cache-root /path/on/drive/full_cache --device cuda --batch-size 1 --shard-size 512
```

The cache directory contains a manifest, checksummed FP16 NumPy shards,
`embeddings.npy` and `accessions.json`. Each matrix row matches the accession
at the same position in the JSON list. After disconnection, mount Drive and
repeat the command with the same settings: verified shards are reused. Only
one writer may use a cache at a time; no locking or concurrent-writer detection
is implemented. Mounted Drive does not guarantee local
filesystem durability; validate checksums after restart or transfer.

Schema 3 hashes UTF-8 FASTA content after decompression, preserving line endings,
and retains execution settings in the identity. It records the original source
filename, byte size and file-byte SHA-256 separately; these are provenance for
the first input, not updated on reuse. Validation checks their format, not the
availability or contents of the original file. Legacy schema 2 can contain a
file-byte digest or content digest; exact legacy identities are reused in place.
For a schema 2 cache created from gzip file bytes, supply the original gzip to
locate it; the digest alone cannot identify an uncompressed equivalent.

Different execution settings normally create a different cache. The
`embed --reuse-compatible` option opts into reuse of a unique completed cache and
warns with both cached and requested execution provenance; it never changes the
reused manifest. A validated completed compatible cache takes precedence over
an incomplete or damaged exact cache. Incomplete candidates with different
execution settings are skipped; otherwise an exact partial cache is resumed.
Multiple completed matches
are listed as an error; use a separate root or request an exact execution identity.
Hardware and runtime changes can affect floating-point results. Corrupt shards are
recomputed; corrupt final files are reassembled from valid shards. A malformed
manifest is rejected and requires manual investigation.

To resume using the delivered cache from the repository root, pass its **parent**
directory as the cache root:

```bash
uv run --no-sync pfpred embed --fasta data/raw/uniprot/human_proteins_2026_04.fasta.gz --cache-root data/derived/track_a/esm2 --device cuda --batch-size 1 --shard-size 512 --reuse-compatible
```

The option permits reuse of vectors produced under different execution settings;
inspect the warning and cached provenance before relying on them. It skips
incomplete caches from other executions. If no compatible completed cache is
found, the command can create a new cache and start fresh inference. Without the
option, runtime drift can also cause fresh inference. The notebook defaults
`REUSE_COMPATIBLE` to `True`, allowing cross-execution reuse with a warning;
set it to `False` to require matching execution settings.

Interrupted writes can leave `.tmp` files. They are not automatically deleted:
legacy temporary names cannot be distinguished reliably from user data. Inspect
them manually with no writer active. Cache validation itself never removes them.

The delivered Track A cache is
`data/derived/track_a/esm2/488ba343753ef122f8f3018107343b4f7a3268d02341c6e80f3a61cd99cdc443`.
It contains 20,429 × 1,280 FP16 vectors; `embeddings.npy` is 52,298,368 bytes
with SHA-256 `0322420ad27dc7622efc69de7636af77f5a0a801e163966c2b0bb32d32b649ce`.
The logical FASTA digest is `5374eb7b23173800a218b9459d6b7ccf23d4a61fa8076d4b8fbcbda3ea427e91`;
the compressed source digest is in `docs/data_sources.md`. Including shards,
the cache occupies approximately 102 MiB.

The manifest records CUDA and software versions but does not record a GPU model
or driver. The T4 extraction is based on the reported workflow, not independently
established by the cache manifest.

Verify without writing:

```bash
uv run pfpred validate-embeddings data/derived/track_a/esm2/488ba343753ef122f8f3018107343b4f7a3268d02341c6e80f3a61cd99cdc443 --fasta data/raw/uniprot/human_proteins_2026_04.fasta.gz
```

## Track B CAFA6 extraction and storage plan

This is a plan, not an extraction already performed. Use the CAFA6 bundle,
not the human UniProt FASTA or its Track A cache:

1. Embed the training proteins represented in `train/train_terms.tsv`, using
   `train/train_sequences.fasta`. Verify that every required training accession
   has exactly one nonempty sequence and record any extra or missing entries
   before extraction. The documented training universe is 82,404 proteins.
2. Form the union of accession IDs from `eval/May2026_groundtruth_NK.tsv`,
   `LK.tsv`, and `PK.tsv`; select their sequences from
   `eval/test_sequences.fasta`. The documented union is 8,023 proteins. Use
   ground-truth files only to select evaluation IDs, not to train or select
   features. Verify that every ID resolves exactly once before extraction.
   Write the selected FASTA under derived storage, with deterministic ordering,
   and record the source files, their SHA-256 digests, selection rule, count,
   and resulting FASTA digest. Do not modify the raw bundle.
3. Reject duplicate normalized accessions within each source or selected FASTA,
   even if their sequences match; investigate conflicts rather than silently
   choosing a record. Keep separate train and GT FASTAs and caches. The
   documented accession overlap is 7,219; this does not establish sequence
   equality. Compare full normalized sequences for overlapping IDs and record
   matches and differences. Use each dataset's own sequence if they differ.
   Identical sequences under different IDs remain separate rows. Do not deduplicate
   across the two caches or assume that matching prefixes imply matching sequences.

For the current local bundle, a read-only accession check found all 82,404
training IDs and all 8,023 GT IDs exactly once in their respective sequence
files, with 7,219 IDs shared. The evaluation FASTA contains 224,121 records;
only the GT union is needed for this plan. Full sequence equality for the
shared IDs has not been established by that check and must be measured.

Store the train and GT caches in distinct Track B directories under derived
storage, or corresponding separate Drive directories, distinct from Track A.
Keep each input outside its cache root. The manifest's FASTA digest, model and
execution identity, per-shard sequence and accession digests, ordered
`accessions.json`, and checksummed artifacts bind rows to their source. Record
the repository commit, source bundle hashes, selection provenance, cache
directories and manifest identities for the run. Validate each cache and join
by accession and dataset, never by presumed row order across files. Compare
cache FASTA hashes with the recorded inputs before downstream use.

The existing `pfpred preflight --fasta ...` and `pfpred embed --fasta ...
--cache-root ... --device cuda --batch-size 1 --shard-size 512` commands can
process each prepared FASTA with the same pinned frozen ESM-2, 1024-residue
prefix and residue mean pooling. The current notebook is Track A-specific: its
human checksum and count gates must not be bypassed and treated as Track B
validation. Establish equivalent Track B input and smoke validation separately
before full extraction. Resume each cache with identical settings; use one writer
per cache and validate after Drive transfers or restarts.

Each FP16 vector has 1,280 values, or 2,560 bytes. Assuming exactly the
documented counts, train vectors occupy 210,954,240 bytes (201.18 MiB) and GT
vectors 20,538,880 bytes (19.59 MiB), totaling 231,493,120 bytes (220.77 MiB)
for one copy. Current caches retain both shards and final matrices: approximately
441.54 MiB combined, excluding NumPy headers, manifests, input FASTAs, model
weights, filesystem overhead and headroom. Initial assembly temporarily holds
shards plus a final-sized temporary matrix; rebuilding an existing final matrix
can additionally retain the old final until replacement. Allow at least another
201.18 MiB for a train rebuild (or 19.59 MiB for a GT rebuild), plus a 512-row
temporary shard of about 1.25 MiB and overhead. Provision additional Drive space
for model files, smoke attempts and interrupted temporary files.

For Phase 5, train labels and vocabulary come only from CAFA6
`train/train_terms.tsv` at t0, with per-aspect protein sets and raw annotations.
Use the GT sequence cache for predictions, retaining the NK/LK/PK membership
and known-at-t0 information for the official evaluation; overlap with t0 train
is part of the temporal benchmark, not permission to train on GT labels. Apply
the frozen CAFA6 graph and IA only at evaluation with the documented `cafaeval`
protocol, including `-known` for PK. Do not use GT labels to fit, select
hyperparameters or thresholds, and do not reuse Track A vocabularies or labels.
