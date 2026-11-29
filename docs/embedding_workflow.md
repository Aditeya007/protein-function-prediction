# Track A ESM-2 extraction

Use `notebooks/colab_embed.ipynb` with a Colab T4 runtime. Clone the repository
separately from the manually transferred `data/raw/uniprot` FASTA on Drive.
Set the repository, FASTA and cache paths in the notebook. The repository
requires Python 3.12 or newer and the locked `embed` extra. The locked Torch,
CUDA and Transformers combination has not yet been validated on Colab; if it
does not work with the runtime, stop and resolve compatibility explicitly.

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

Cache identity binds the FASTA digest, model configuration and revision,
execution versions and precision, batch size, and shard size. Corrupt shards are
recomputed; corrupt final files are reassembled from valid shards. A malformed
manifest is rejected and requires manual investigation.
