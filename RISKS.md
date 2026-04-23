# Known Risks and Silent Bugs

Findings from a code audit conducted before shelving. Fix before resuming
training; each of these can silently waste budget.

## 1. Shared expert is randomly initialized, not from Ouro FFN — CRITICAL

**Where:** `src/modeling_hlomoe.py`, `HLoMoESparseMoE.__init__`.

The docstring/design claims the always-active shared expert is initialized
from Ouro's dense SwiGLU FFN. The code constructs a fresh
`OLMoEExpertMLP(hidden_size, intermediate_size)` with Kaiming init —
nothing is copied from Ouro. Shapes wouldn't permit a direct copy anyway
(Ouro intermediate=5632 vs expert intermediate=1024); a projection or SVD
reduction is needed if the claim is to hold.

**Consequence:** every token passes through an untrained 1024-wide MLP
during Phase 1. The router is trying to learn on top of noisy additive
output from the shared expert. Loss signal is polluted.

**Fix options:**
- Accept random init and document it (simplest).
- Project Ouro FFN (5632 → 1024) via truncated SVD and copy as warm start.
- Freeze the shared expert OFF during Phase 1 (zero it out, disable the
  residual add) and enable only in Phase 2.

## 2. Depth-aware bias is never updated in Phase 1

**Where:** `scripts/train_phase1.py`, MoE forward call.

`HLoMoESparseMoE.forward(..., training_bias_update=True)` is required to
update the per-expert-per-depth load-balancing bias. Phase 1's training
script never passes `True`. So the bias buffer remains zero and the
designed "no-aux-loss" load balancing is **not running**.

**Consequence:** no load balancing in Phase 1. Expect routing skew or
collapse unless the router's own gradient signal happens to spread load.

**Fix:** pass `training_bias_update=True` in Phase 1 and 2 training
forwards. Verify the `depth_bias` buffer changes across steps.

## 3. Data iterator state is not saved on checkpoint

**Where:** `scripts/train_phase1.py` resume path.

Optimizer and scheduler state are saved/restored. The streaming dataset
iterator is not. On resume, the stream restarts and the data order differs
— tokens from the interrupted run will be re-seen, and tokens scheduled
for steps beyond the crash will be skipped (or re-seen again).

**Consequence:** on RunPod spot, every preemption silently wastes tokens.
Over a 5 B-token run with a few preemptions this can be significant.

**Fix options:**
- Use a deterministic pre-tokenized shard layout (`--pt-data-dir`) and
  save `(shard_idx, offset_within_shard)` at every checkpoint.
- Replace streaming shuffle with a seeded permutation of shard indices
  keyed to the global step.

## 4. No dead-expert / routing-collapse alarms

**Where:** `src/trainer.py`, `RoutingMetrics`.

Per-expert utilization CV is computed but only printed every 10 log
events, never sent to wandb, and there are no thresholds (e.g., "warn
if any expert sees <1 % of tokens"). Entropy is logged per loop but
without a trajectory check.

**Consequence:** a silent collapse (k experts eat 95 % of tokens) can
run for hours before anyone notices.

**Fix:** log per-expert utilization histogram to wandb every N steps;
add a WARN-level assertion on `min_utilization < 0.001`.

## 5. No explicit memory budget / no FSDP

**Where:** trainer, all phase scripts.

Single-GPU only. No FSDP or ZeRO. Grad checkpointing is supported via
`--grad-checkpoint`. Full state dict is ~24 GB on disk; with bf16
AdamW state, Phase 2/3 is tight on a 40 GB card and plausibly fits 80 GB.

**Consequence:** a wrong RunPod tier (A10 24 GB, L4 24 GB) OOMs instantly.
If a future Phase 2 needs more headroom, there's no distributed fallback.

**Fix:** add a dry-run memory check script that builds the Phase-N model
+ optimizer state and prints peak VRAM before the training pod is rented.

## Secondary concerns (not blockers)

- **GRU state not detached between loop passes.** Gradients backprop through
  all 4 loops. Fine at seq_len=2048 but if sequences grow, consider
  truncated BPTT.
- **flash-attn not pre-installed by `setup_runpod.sh`**, and flash-attn
  compatibility with Ouro's loop structure is untested.
- **bf16 training without enforced fp32 master weights.** AdamW momentum
  will be stored in the same dtype as params. Consider `bitsandbytes.AdamW8bit`
  or manual fp32 master param groups for stability.
- **Phase-3 chat-template handling across 4 dataset formats is unverified.**
  The interleaving code exists but has never been exercised end-to-end.
