# Reproduction / Resumption Guide

For future-you (or a collaborator) picking this up. Read `RISKS.md` first —
there are silent bugs to fix before any real training.

## Environment

- Target platform: Linux (RunPod). Windows works for forward-pass / smoke
  testing only; PyArrow + CUDA DLL ordering on Windows is fragile.
- GPU: A100 80 GB minimum, H100 80 GB recommended.
- Python 3.10+.

### Setup

```bash
# On a fresh RunPod:
bash setup_runpod.sh

# Install flash-attn separately — not included by default, and loop
# attention is 4x slower without it:
pip install flash-attn --no-build-isolation
```

## Weights

Already extracted and committed to `checkpoints/` are references to:
- `olmoe_experts.pt` (~13 GB, 64 experts × 16 MoE layers)
- `hlomoe_assembled.pt` (~11 GB, full assembled model)
- `ouro_shapes.json` (shape manifest)

These are too large for GitHub. Either:
- Re-run `scripts/extract_weights.py` which pulls from HuggingFace.
- Or host them on HuggingFace Hub / a RunPod network volume.

## Pre-flight test ladder

Run in order. Do not skip ahead. Each step is cheap (<30 min on a small GPU).

| # | Command | Pass criterion |
|---|---|---|
| 1 | `pytest tests/test_forward_mini.py` | All shape/dtype/entropy asserts pass |
| 2 | `python scripts/test_router_isolated.py` | GRU state threads, bias updates only under flag |
| 3 | `python scripts/verify_forward.py` | Logits finite, per-loop hidden states differ |
| 4 | Single-batch overfit: 200 steps on one 4 K-token batch | Loss drops near zero, router entropy drops, at least one expert dominates |
| 5 | Assert `training_bias_update=True` wired into Phase 1 | `depth_bias` buffer changes across steps — currently fails (see `RISKS.md` §2) |
| 6 | Mini Phase 1: 1 000 steps on 10 M tokens of FineWeb-Edu | Entropy decreases monotonically; no expert <1 % utilization |
| 7 | Resume test: save at step 50 → kill → resume → run to 100 | Loss trajectory matches uninterrupted baseline within noise |
| 8 | Phase 2 memory dry-run: build model + LoRA + AdamW state | Peak VRAM < GPU limit with margin |

Tests 4–6 are the ones that most often expose silent MoE bugs. Do not
launch Phase 1 proper until all of 1–8 pass.

## Tokenizing FineWeb-Edu

Do this on a CPU machine or cheap pod — do not pay GPU rates:

```bash
python scripts/prepare_corpus.py --dataset fineweb-edu --target-tokens 5_000_000_000 --out data/fineweb_edu_packed/
python scripts/tokenize_corpus.py --input data/fineweb_edu_packed/ --tokenizer ByteDance/Ouro-2.6B --seq-len 2048 --out data/fineweb_edu_pt/
```

Push the resulting `.pt` shards to a RunPod network volume. Training pod
reads them via `--pt-data-dir`.

## Launching Phase 1

```bash
python scripts/train_phase1.py \
  --pt-data-dir /workspace/data/fineweb_edu_pt \
  --batch-size 4 --seq-len 2048 \
  --lr 1e-4 --warmup 100 \
  --max-steps 610000 \
  --grad-checkpoint \
  --checkpoint-dir /workspace/checkpoints \
  --save-every 2000 \
  --wandb-project hlomoe-phase1
```

Save checkpoints to a **persistent network volume**, not pod-local disk.
Spot preemption wipes pod disk.

## Phase 2 and Phase 3

Not runnable yet — neither dataset prep nor the remaining `RISKS.md` items
have been addressed. Scripts exist (`train_phase2.py`, `train_phase3.py`)
as reference implementations.

## State at time of shelving (2026-04-23)

- Model assembly verified, forward pass correct (`verify_forward.py`).
- Phase 1 smoke test: 10 steps only, bs=1, seq_len=256. Entropy flat at
  log(64) — too few steps to conclude router learning.
- No production training data tokenized.
- 5 silent bugs/risks documented in `RISKS.md` — fix before Phase 1.
- Hardware budget (low 4-fig for Phase 1, low-to-mid 5-fig end-to-end) is
  the reason work is paused.
