# Training Plan

Three-phase curriculum: router-only → router+LoRA on experts → SFT.
All three phases keep Ouro attention, embeddings, and most norms frozen.

## Phase 1 — Router only

| Setting | Value |
|---|---|
| Trainable | `RMoERouter` GRU + linear (~30 M params) |
| Frozen | All Ouro, all 64 OLMoE experts, shared expert (see risk note), lm_head |
| Data | FineWeb-Edu, streaming or pre-tokenized `.pt` shards |
| Token budget | 5 B |
| Steps | ~610 K at bs=4, seq_len=2048 |
| LR | 1e-4, cosine, 100-step warmup |
| Optimizer | AdamW (bf16 weights, fp32 master NOT explicitly enforced) |
| Grad clip | 1.0 |
| Script | `scripts/train_phase1.py` |

**Note:** 30 M params × 5 B tokens ≈ 167 tokens/param. That's well above the
Chinchilla 20:1 line, so budget is plausibly sufficient, but unverified —
the only run so far is a 10-step smoke test with flat entropy.

## Phase 2 — LoRA on experts + continued router fine-tuning

| Setting | Value |
|---|---|
| Trainable | Router GRU + LoRA r=16 on each expert's `gate_proj` and `down_proj` (NOT `up_proj`) |
| Trainable param count | ~130 M (router ~30 M + LoRA ~100 M) |
| Frozen | Expert base weights, Ouro attention/norms/embeddings |
| Activation change | **SiLU → ReLU²** inside experts for ~90–95 % internal sparsity |
| Data | FineWeb-Edu + OpenWebMath mix (20 B total) |
| LR | router 1e-4, LoRA 5e-5 (separate param groups) |
| Script | `scripts/train_phase2.py` |

**Why separate LRs:** lower LR on LoRA prevents catastrophic drift of the
rank-16 adapter relative to the frozen expert base.

## Phase 3 — SFT (instruction tuning)

| Setting | Value |
|---|---|
| Trainable | Router + Phase-2 LoRA + **lm_head unfrozen** |
| Frozen | Expert base weights, Ouro attention/norms/embeddings |
| Loss mask | CE only on assistant turns (user/system tokens → label=-100) |
| Data mix | 40 % OpenHermes-2.5, 30 % UltraChat-200k, 20 % MetaMathQA, 10 % CodeFeedback |
| Token budget | ~500 M |
| LR | router 5e-5, LoRA 2e-5, lm_head 2e-5 |
| Script | `scripts/train_phase3.py` |

## Dataset inventory

| Dataset | Phase | On disk? |
|---|---|---|
| FineWeb-Edu (5 B tokens) | 1 | **No** — only ~1.6 M tokens of test shards in `data/` |
| FineWeb-Edu + OpenWebMath (20 B) | 2 | No |
| OpenHermes-2.5 | 3 | No |
| UltraChat-200k | 3 | No |
| MetaMathQA | 3 | No |
| CodeFeedback | 3 | No |

**Action required before Phase 1:** tokenize FineWeb-Edu to packed `.pt`
shards on a cheap CPU machine, push to persistent RunPod volume. Do **not**
pay GPU rates to tokenize.

## Hardware sizing (RunPod)

| Phase | Minimum | Recommended |
|---|---|---|
| 1 | A100 80 GB | H100 80 GB (bf16 matmul ~3× faster per dollar typical) |
| 2 | A100 80 GB + grad checkpointing | H100 80 GB |
| 3 | A100 80 GB | H100 80 GB, multi-GPU if you want the published 512-seq/step batch |

- No FSDP is implemented. Single-GPU only. If Phase 2/3 OOMs, the options
  are grad checkpointing (already supported via `--grad-checkpoint`) or
  adding FSDP (not trivial — requires wrapping `HLoMoEDecoderLayer`).
- `flash-attn` is **not** pre-installed by `setup_runpod.sh`. Install
  before running: looped attention without flash-attn is 4× the work.

## Budget sketch (order of magnitude)

Numbers are rough; treat as "does this fit a hobbyist budget" check, not a quote.

| Phase | Tokens | Est. A100-hours | Est. H100-hours |
|---|---|---|---|
| 1 | 5 B | ~200–400 | ~80–150 |
| 2 | 20 B | ~800–1600 | ~300–600 |
| 3 | 0.5 B | ~20–40 | ~8–16 |

At typical RunPod spot prices (A100 ≈ $1.2–1.9/hr, H100 ≈ $2.5–3.5/hr) that's
low four-figures for Phase 1, mid four-figures to low five-figures for
Phase 1+2+3. These numbers are why the project is shelved pending sponsor/budget.

## Pre-flight ladder (gate before spending on Phase 1)

See `REPRODUCE.md` for the exact test sequence.
