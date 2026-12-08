# Data and artifact contracts

The training TSV requires a unique `id` per row. Its optional `npz` column names a file
relative to `npz_root`; otherwise row `i` uses `<i>.npz` (zero-based). The pinned
FdAudio `scripts/extract_audio_latents.sh` produces the per-row NPZ files and
ordered TSV. Each NPZ must contain `mean`, `text_features`, and
`text_features_c` from T5+CLAP preprocessing. Preserve row order; `caption` is
optional provenance and is not read by training.
For `extract_real`, add an `audio` column containing each audio file path relative to
the TSV directory. The upstream cache TSV does not supply this column. Preserve
exactly the same row order and IDs when adding it.

Evaluation TSV: unique `id`, `caption`. Supply one fixed caption per clip.
The generation wrapper checks that the output IDs and count match the manifest
and verifies the audio format.

Full real-feature pool: `torch.save({'ids': [...], 'features': tensor[N,2048],
'source_tsv_sha256': SHA256}, path)`. The ordered IDs and SHA256 must equal the
training TSV order and file hash. At each optimizer step, 2,048 rows are sampled uniformly
without replacement using the fixed step-indexed seed. The optional raw-audio
extractor reads the `audio` column, converts to mono at 16 kHz, and trims or pads to
160,256 samples. Exact replay requires the archived real-feature pool.

Portable bank: `model` float32[1024,2048], `real` float32[2048,2048],
`initialization_sha256`, `train_manifest_sha256`, optionally ordered reference IDs.
The `real` tensor is retained for the historical bank schema but is not used as
the real side of the selected method: training reads `full_real_pool` instead.
Shared-initialization comparisons must use aligned query plans and real-pool
sampling rules. Generated banks must match each initialization.

Query plan: `noise_seed_base`, `query_count_per_step=64`, `steps`, `entries`.
Each entry contains 64 `query_indices`, 64 `noise_seed_slots`, and `noise_seed_base`.
At step s, slot j uses `noise_seed_base + s*10007 + j*1000003`, matching the
archived per-sample seeding convention. One row corresponds to a cached audio/text
pair.

The paper runs used 45,173 cleaned training rows and 42,101 eligible
queries after excluding the 1,024 generated-bank and 2,048 legacy real-bank rows
from the *query plan*. Those excluded rows remain eligible for per-step real
reference sampling from the full pool. The `prepare` command requires at least
12,288 training rows for this bank initialization. Exclude validation and test
YouTube IDs before extracting training caches.
