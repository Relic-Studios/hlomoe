# Tier 2 Runbook — "Does the Architecture Work?"

**Goal:** produce one publishable figure showing learned RMoE routing beats
random top-k routing on held-out FineWeb-Edu. This does **not** produce a
good model. It proves the thesis isn't broken.

**Budget:** ~$30–80 on RunPod H100 spot, end to end.
**Wall time:** ~8–12 hours of pod time (two 3–4 h runs + setup + debug slack).
**Tokens:** 100 M per run × 2 runs = 200 M total.

> **Patches are already applied on branch `tier2`.** `git checkout tier2` to
> get the pre-flight fixes and the `--random-routing` ablation flag. The
> diffs in Step 1 and Step 2 below document what changed; you don't need to
> apply them yourself. Verify with `python tests/test_tier2_toggles.py`.

Do not skip Step 1. Do not skip Step 5. Everything else is rearrangeable.

---

## Step 1 — Pre-flight fixes

Two bugs from `RISKS.md` must be patched or the figure is meaningless.

### Fix A — enable the depth-aware bias update (`RISKS.md` §2)

`src/modeling_hlomoe.py` line 123. Flip the default so the bias actually
updates during training. The inner `and self.training` gate still protects
eval-mode from changing the buffer.

```diff
-        training_bias_update: bool = False,
+        training_bias_update: bool = True,
```

**Verify:** after ~50 steps, `model.layers[0].mlp.router.depth_bias`
should have non-zero values and should differ across loop-depth indices.

### Fix B — neutralize the random-init shared expert (`RISKS.md` §1)

The shared expert is randomly initialized despite the docstring claim. For
Tier 2 the cleanest move is to **disable its residual contribution** — that
way the router alone is responsible for all routing signal, and the
learned-vs-random ablation is scientifically clean.

`src/modeling_hlomoe.py` around line 173:

```diff
-        # Shared expert: always active
-        shared_out = self.shared_expert(x_flat)
-        output = output + shared_out
+        # Shared expert: DISABLED for Tier 2 validation run.
+        # Re-enable with Ouro-FFN SVD init for real Phase 1. See RISKS.md §1.
+        if getattr(self, "use_shared_expert", False):
+            shared_out = self.shared_expert(x_flat)
+            output = output + shared_out
```

And in `HLoMoESparseMoE.__init__`, add:

```python
self.use_shared_expert = False  # Tier 2: disabled; flip True after SVD init
```

**Verify:** gradient norm on `shared_expert.*` parameters is 0 after a
backward pass.

---

## Step 2 — Add the random-routing ablation

This is the baseline we compare against. Add a single flag to
`HLoMoESparseMoE` that replaces the router output with uniform random
top-k selection.

In `HLoMoESparseMoE.__init__`:

```python
self.random_routing = False  # set True for baseline run
```

In `HLoMoESparseMoE.forward`, replace the router call (line ~135) with:

```python
if self.random_routing:
    # Uniform random logits; GRU state becomes identity (no-op update).
    router_logits = torch.randn(
        B, S, self.n_experts, device=x.device, dtype=x.dtype
    )
    new_gru_state = rmoe_state[self.moe_layer_idx]  # unchanged
else:
    router_logits, new_gru_state = self.router(x, gru_state, current_ut)
rmoe_state[self.moe_layer_idx] = new_gru_state
```

Then add a helper on the model:

```python
def set_random_routing(self, flag: bool):
    for layer in self.layers:
        if hasattr(layer.mlp, "random_routing"):
            layer.mlp.random_routing = flag
```

Baseline run: call `model.set_random_routing(True)` before training starts.
Baseline router params will still be "trained" by optimizer but have zero
gradient because their output is replaced — which is fine, this is the
null-hypothesis condition.

---

## Step 3 — Data prep (do this on a CPU machine, free)

```bash
python scripts/prepare_corpus.py \
  --dataset fineweb-edu \
  --target-tokens 105_000_000 \
  --out data/fineweb_edu_tier2/

python scripts/tokenize_corpus.py \
  --input data/fineweb_edu_tier2/ \
  --tokenizer ByteDance/Ouro-2.6B \
  --seq-len 2048 \
  --out data/fineweb_edu_tier2_pt/
```

Hold out the last 2 M tokens as a validation split (`val.pt`). 100 M for
train, 2 M for val. Push both to a RunPod network volume (e.g.
`/workspace/vol/data/tier2/`).

---

## Step 4 — Launch on RunPod H100 spot

Spin up one H100 80 GB spot pod. Install flash-attn (`setup_runpod.sh`
doesn't do this automatically) and verify the forward pass first:

```bash
bash setup_runpod.sh
pip install flash-attn --no-build-isolation
python scripts/verify_forward.py    # must pass before launching either run
```

### Run A — learned RMoE routing

```bash
python scripts/train_phase1.py \
  --pt-data-dir /workspace/vol/data/tier2_pt \
  --val-data /workspace/vol/data/tier2_pt/val.pt \
  --batch-size 4 --seq-len 2048 \
  --lr 1e-4 --warmup 100 \
  --max-steps 25000 \
  --eval-every 500 \
  --grad-checkpoint \
  --checkpoint-dir /workspace/vol/ckpt/tier2_learned \
  --save-every 5000 \
  --wandb-project hlomoe-tier2 \
  --wandb-run-name learned-rmoe \
  --seed 42
```

### Run B — random top-k baseline (same seed, same tokens)

Add a `--random-routing` flag to `train_phase1.py` that calls
`model.set_random_routing(True)` after assembly. Then:

```bash
python scripts/train_phase1.py \
  --pt-data-dir /workspace/vol/data/tier2_pt \
  --val-data /workspace/vol/data/tier2_pt/val.pt \
  --batch-size 4 --seq-len 2048 \
  --lr 1e-4 --warmup 100 \
  --max-steps 25000 \
  --eval-every 500 \
  --grad-checkpoint \
  --checkpoint-dir /workspace/vol/ckpt/tier2_random \
  --save-every 5000 \
  --wandb-project hlomoe-tier2 \
  --wandb-run-name random-topk \
  --seed 42 \
  --random-routing
```

**Run A and Run B use identical seeds, identical token order, identical
everything except the routing mechanism.** Any divergence in val loss is
attributable to learned routing.

---

## Step 5 — Metrics that must be logged

These are the minimum set. Without them you have nothing to plot.

Per step (to wandb):
- `train/loss`, `train/ppl`, `train/grad_norm`
- `train/router_entropy/loop_{0,1,2,3}` (4 scalars)

Every 500 steps (to wandb):
- `val/loss`, `val/ppl` on the held-out 2 M-token split
- `routing/utilization_histogram` (64-bin histogram of tokens per expert)
- `routing/min_utilization`, `routing/utilization_cv`
- `routing/overlap_between_loops` — fraction of (token, expert) pairs
  that appear in both loop 0 and loop 3's top-8. Low overlap means the
  GRU state is actually producing depth-dependent routing.

Every 5000 steps: full checkpoint to network volume.

Add alarms:
- If `routing/min_utilization < 0.001` for 3 consecutive logs → WARN in stdout
- If `train/loss` increases by >0.5 over 500 steps → WARN
- If any `router_entropy/loop_*` is NaN → abort

---

## Step 6 — Success criteria (the figure)

Main plot: **val loss vs. tokens seen**, two curves.

| Outcome | Interpretation |
|---|---|
| Learned below random by ≥0.05 nats by 100 M tokens, gap growing | **Works.** RMoE routing adds learnable signal. |
| Learned within ±0.02 of random | **Doesn't work at this scale.** Either bug, or 100 M is too little, or architecture is a wash. |
| Learned above random | **Broken.** Router is actively hurting. Debug before spending more. |

Secondary plots for the writeup:
- Router entropy per loop (4 traces) over steps — learned should decrease
  visibly; random is constant at `log(64) ≈ 4.16`.
- Per-expert utilization histogram at end — learned should show structure
  (some experts more used than others, none at zero); random is flat.
- Loop-to-loop routing overlap — learned should be meaningfully below 1.0
  (GRU state differentiates loops); random is ~`top_k / n_experts = 0.125`.

---

## Step 7 — Checklist before pressing "go"

- [x] Fix A applied on branch `tier2`
- [x] Fix B applied on branch `tier2`
- [x] Random-routing ablation added on branch `tier2`
- [x] `--random-routing` flag plumbed into `train_phase1.py`
- [ ] `python tests/test_tier2_toggles.py` passes on the actual training pod
- [ ] 100 M tokens of FineWeb-Edu tokenized to `.pt`, pushed to network volume
- [ ] 2 M-token held-out val split exists and is not in train shards
- [ ] `verify_forward.py` passes on the exact pod that will run training
- [ ] flash-attn installed
- [ ] wandb project created, keys set
- [ ] Both runs launch from identical seed and same data dir
- [ ] Alarms configured (min_utilization, loss increase, NaN entropy)

If every box is checked and you launch both runs, you will have a result
in roughly 8 hours for roughly $30–50. If the result is "works," this
unlocks the conversation about funding the full Phase 1.
