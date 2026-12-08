# DriftAudio

Official PyTorch implementation of [*DriftAudio: Marginal Drifting for Distributional Post-Training of One-Step Text-to-Audio Generators*](https://arxiv.org/abs/2609.27598).

[Audio demo](https://xingyuaudio.github.io/driftaudio-demo/) · [Model weights](https://huggingface.co/xingyuchen-8/DriftAudio)

DriftAudio improves a pretrained one-step text-to-audio generator by matching its marginal audio distribution to real audio in a frozen PANNs feature space. The generator remains text-conditioned, and inference still takes one model step.

## Checkpoints

The [Hugging Face release](https://huggingface.co/xingyuchen-8/DriftAudio) contains the two paper-selected generator checkpoints:

| Initialization | Checkpoint | Training step |
|---|---|---:|
| MeanAudio-S-Full | [`driftaudio_from_meanaudio_s_full_step4400.pth`](https://huggingface.co/xingyuchen-8/DriftAudio/blob/main/driftaudio_from_meanaudio_s_full_step4400.pth) | 4,400 |
| FdAudio | [`driftaudio_from_fdaudio_step1800.pth`](https://huggingface.co/xingyuchen-8/DriftAudio/blob/main/driftaudio_from_fdaudio_step1800.pth) | 1,800 |

These files contain generator weights only. The upstream text encoders, VAE, and vocoder are required for inference. Place a downloaded checkpoint in `assets/` or pass its path with `--checkpoint`.

## Setup

The release environment uses Python 3.10 and PyTorch 2.6.0 with CUDA 12.4. The generator backend is pinned to [FdAudio](https://github.com/nobel861017/FdAudio).

```bash
git clone https://github.com/xingyuaudio/DriftAudio.git
cd DriftAudio
python -m venv .venv
source .venv/bin/activate
git clone https://github.com/nobel861017/FdAudio.git third_party/FdAudio
git -C third_party/FdAudio checkout 6a0c9c79fd42c643b6474182b1105d596fc5e69d
python -m pip install -r requirements-cuda124.txt
python -m pip install -e third_party/FdAudio
python -m pip install --no-deps -e .
```

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and download the upstream inference assets and a DriftAudio checkpoint:

```bash
hf download kph68/FdAudio \
  v1-16.pth best_netG.pt music_speech_audioset_epoch_15_esc_89.98.pt \
  --local-dir third_party/FdAudio/weights
hf download xingyuchen-8/DriftAudio \
  driftaudio_from_meanaudio_s_full_step4400.pth --local-dir assets
```

FdAudio fetches `google/flan-t5-large` on first use. For the FdAudio-initialized DriftAudio model, use the second checkpoint in the table above.

## Generate audio

Provide a tab-separated manifest with `id` and `caption` columns. For example, with the included one-row [`examples/prompts.tsv`](examples/prompts.tsv) and a downloaded checkpoint:

```bash
python -m driftaudio.generate \
  --upstream third_party/FdAudio \
  --manifest examples/prompts.tsv \
  --expected-count 1 \
  --checkpoint assets/driftaudio_from_meanaudio_s_full_step4400.pth \
  --output outputs/example
```

The wrapper uses the paper's one-step generation settings and writes 16-kHz FLAC files. Use a different output directory for each run. See `python -m driftaudio.generate --help` for the arguments.

## Post-train a model

Training uses 64 current samples, 2,048 real features resampled each step from the cached training pool, and a 1,024-feature generated FIFO bank. Both initializations use the same objective and optimizer settings.

Prepare the train manifest and T5+CLAP caches using the [data format guide](docs/data.md). The templates use the VAE and vocoder downloaded during setup. Place the initialization checkpoint in `assets/` or set `paths.initialization` in the config. For FdAudio, run `hf download kph68/FdAudio fdaudio.pth --local-dir assets`. Convert a trusted PANNs Cnn14 checkpoint to the tensor-only format with `python -m tools.convert_panns_checkpoint --help`.

```bash
python -m driftaudio.extract_real \
  --manifest data/train.tsv \
  --panns assets/panns_tensor_only.pt \
  --output data/real_features.pt

python -m driftaudio.prepare \
  --config configs/from_fdaudio.json \
  --real-features data/real_features.pt \
  --output data/prepared_fd \
  --steps 1800
```

Set `paths.bank` and `paths.query_plan` in the config to the files created by `prepare`, then run:

```bash
python -m driftaudio.train \
  --config configs/from_fdaudio.json \
  --output outputs/train_fd
```

For MeanAudio-S-Full, run `hf download AndreasXi/MeanAudio meanaudio_s_full.pth --local-dir assets`. Use `configs/from_meanaudio_s_full.json` and `--steps 4400` when preparing a separate bank and query plan. The [method note](METHOD.md) describes the update.

## Evaluation

The paper evaluates 877 available AudioCaps test clips using one fixed caption per clip. The [evaluation protocol](EVALUATION.md) gives the manifest format and the pinned evaluator commands. The reported metrics are FAD (VGGish), FD/KL/IS (PANNs), and LAION-CLAP score.

| Model | FAD ↓ | FD ↓ | KL ↓ | IS ↑ | CLAP ↑ |
|---|---:|---:|---:|---:|---:|
| From MeanAudio-S-Full | 1.111 | 12.715 | 1.207 | 9.834 | 0.325 |
| From FdAudio | 0.987 | 12.609 | 1.244 | 10.169 | 0.335 |

These are the original paper measurements. Exact numerical replay requires the original manifests, audio, and preprocessing caches, which are outside this release.

## Tests and citation

```bash
python -m unittest discover -s tests -v
```

```bibtex
@article{chen2026driftaudio,
  title={DriftAudio: Marginal Drifting for Distributional Post-Training of One-Step Text-to-Audio Generators},
  author={Chen, Xingyu and Ma, Fei and Zhao, Sipei},
  journal={arXiv preprint arXiv:2609.27598},
  year={2026}
}
```

The repository code is MIT-licensed. Model weights and upstream components have separate terms; in particular, the official FdAudio model card labels its weights [CC BY-NC-SA 4.0](https://github.com/nobel861017/FdAudio/blob/main/MODEL_CARD.md). See [third-party notices](THIRD_PARTY_NOTICES.md).

