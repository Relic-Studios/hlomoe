# HLoMoE — Hybrid Looped Mixture-of-Experts Architecture

Fuses **Ouro-2.6B** (universal/looped transformer) with **OLMoE** sparse experts,
routed by a recurrent GRU-based router (**RMoE**) that threads state across loop passes.

## Base models

| Component | Model | Key shapes |
|---|---|---|
| Backbone | ByteDance/Ouro-2.6B | 48 physical layers, 4 loop passes (≈192 effective), hidden=2048, intermediate=5632, vocab=49152 |
| Experts | allenai/OLMoE-1B-7B-0924 | 64 experts, top-8, expert intermediate=1024, hidden=2048 |

Hidden sizes match exactly (2048), which is the reason this fusion is
geometrically possible without projection layers.

## Layer layout

- 48 Ouro decoder layers total, executed 4×.
- **Every third layer (indices 0, 3, 6, ..., 45 → 16 layers) has its dense FFN
  replaced by `HLoMoESparseMoE`.** The other 32 physical layers retain Ouro's
  dense SwiGLU FFN (intermediate=5632).
- `input_layernorm` and `post_attention_layernorm` are reused from the
  corresponding Ouro layer (not OLMoE's).

## The MoE block (`HLoMoESparseMoE`)

Per token:
1. Router produces logits over 64 experts (conditioned on GRU state + current loop index).
2. Softmax → top-8 selection → renormalize.
3. Selected expert outputs mixed by router weights (differentiable).
4. **Shared expert output added unconditionally** to every token.
5. Depth-aware bias (per-expert, per-loop-depth, `.detach()`-ed) added to router logits
   to steer load balance without an auxiliary loss.

**Known issue — see `RISKS.md`:** the shared expert is constructed with random
weights despite a docstring claim of being initialized from Ouro's dense FFN.

## The router (`RMoERouter`)

- Linear(hidden=2048 → 64) for expert logits.
- GRU (hidden=256, fp32) that consumes the sequence-pooled hidden state and
  produces a state carried **across the 4 loop passes** of the same token batch.
- Depth-aware bias buffer of shape `(64 experts, 4 depths)`, updated under
  `@torch.no_grad()` only when `training_bias_update=True` is passed to the
  MoE forward.

### Loop-state threading

State is held in a `RMoEState` object indexed by MoE layer index. Each of the
16 MoE layers has its own GRU state, updated in-place per loop pass. State is
**not detached** between passes — gradients flow through all 4 loops of a step.

## Dimension bridge summary

| Tensor path | Shape |
|---|---|
| Token hidden | (B, T, 2048) |
| Router input (pooled) | (B, 2048) fp32 |
| Router logits | (B, 64) |
| Expert MLP gate/up/down | intermediate=1024 |
| Dense FFN (non-MoE layers) | intermediate=5632 |
| Shared expert (always-on) | intermediate=1024 |
| GRU state per MoE layer | (B, 256) fp32 |

## Key files

| Path | Purpose |
|---|---|
| `src/modeling_hlomoe.py` | `HLoMoEDecoderLayer`, `HLoMoESparseMoE`, `OLMoEExpertMLP`, model assembly |
| `src/router.py` | `RMoERouter`, `RMoEState`, depth-aware bias logic |
| `src/trainer.py` | Training loop, `RoutingMetrics` utilization tracking |
| `scripts/extract_weights.py` | Pulls OLMoE expert weights → `checkpoints/olmoe_experts.pt` |
| `scripts/verify_forward.py` | End-to-end forward pass correctness check |
| `checkpoints/ouro_shapes.json` | Tensor-shape manifest from the assembled model |
