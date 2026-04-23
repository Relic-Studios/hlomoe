"""
Mini forward pass test — no pretrained weights, no GPU required.

Creates a tiny HLoMoE model (hidden=64, 4 layers, 2 MoE, 8 experts) and
verifies the full forward pass logic: shapes, dtypes, loop differentiation,
router entropy range. Runs in ~2s on CPU.

Run from hlomoe/ directory:
  python -m pytest tests/test_forward_mini.py -v
  # or directly:
  python tests/test_forward_mini.py
"""

import sys
import math
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Mini Ouro stubs ───────────────────────────────────────────────────────────

class MiniConfig:
    hidden_size = 64
    num_hidden_layers = 4
    num_attention_heads = 4
    num_key_value_heads = 4
    rms_norm_eps = 1e-5
    use_cache = False
    layer_types = ["full_attention"] * 4
    total_ut_steps = 2
    vocab_size = 256
    _attn_implementation = "eager"


class MiniRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * self.weight / (x.pow(2).mean(-1, keepdim=True) + self.eps).sqrt()


class MiniAttention(nn.Module):
    """Minimal self-attention that matches OuroAttention's call signature."""

    def __init__(self, config: MiniConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.hidden_size // config.num_attention_heads
        H = config.hidden_size
        self.q_proj = nn.Linear(H, H, bias=False)
        self.k_proj = nn.Linear(H, H, bias=False)
        self.v_proj = nn.Linear(H, H, bias=False)
        self.o_proj = nn.Linear(H, H, bias=False)
        self.scaling = self.head_dim ** -0.5

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, use_cache=False, cache_position=None,
                position_embeddings=None, current_ut=0, **kwargs):
        B, S, H = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, S, -1, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, S, -1, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, S, -1, self.head_dim).transpose(1, 2)

        # Apply simple RoPE-free attention (no RoPE needed for shape test)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        scores = F.softmax(scores, dim=-1)
        out = torch.matmul(scores, v)
        out = out.transpose(1, 2).contiguous().view(B, S, H)
        return self.o_proj(out), None  # (hidden_states, present_key_value)


class MiniFFN(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.up = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.down = nn.Linear(hidden_size * 2, hidden_size, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.up(x)))


class MiniDecoderLayer(nn.Module):
    """Ouro-compatible decoder layer — matches call signature and return type."""

    def __init__(self, config: MiniConfig, layer_idx: int):
        super().__init__()
        self.self_attn = MiniAttention(config, layer_idx)
        self.mlp = MiniFFN(config.hidden_size)
        self.input_layernorm = MiniRMSNorm(config.hidden_size)
        self.input_layernorm_2 = MiniRMSNorm(config.hidden_size)
        self.post_attention_layernorm = MiniRMSNorm(config.hidden_size)
        self.post_attention_layernorm_2 = MiniRMSNorm(config.hidden_size)
        self.attention_type = config.layer_types[layer_idx]

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, use_cache=False, cache_position=None,
                position_embeddings=None, current_ut=0, **kwargs):
        residual = hidden_states
        h, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            current_ut=current_ut,
            **kwargs,
        )
        hidden_states = residual + self.input_layernorm_2(h)
        residual = hidden_states
        hidden_states = residual + self.post_attention_layernorm_2(
            self.mlp(self.post_attention_layernorm(hidden_states))
        )
        return hidden_states  # tensor, not tuple (same as OuroDecoderLayer)


class MiniOuroModel:
    """Minimal stand-in for ouro_model passed to HLoMoEModel.from_pretrained_components."""

    def __init__(self):
        cfg = MiniConfig()
        self.model = self._inner = _Inner(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def parameters(self):
        yield from self.model.embed_tokens.parameters()
        yield from self.lm_head.parameters()


class _Inner:
    def __init__(self, config):
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.norm = MiniRMSNorm(config.hidden_size)
        self.rotary_emb = _TrivialRotary()
        self.early_exit_gate = nn.Linear(config.hidden_size, 1, bias=False)
        self.total_ut_steps = config.total_ut_steps
        self.layers = nn.ModuleList([
            MiniDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        ])


class _TrivialRotary(nn.Module):
    """Returns (None, None) so we skip RoPE in mini attention."""

    def forward(self, hidden_states, position_ids):
        return None, None


# ── HLoMoE assembly with mini components ─────────────────────────────────────

def build_mini_hlomoe():
    from src.modeling_hlomoe import HLoMoEModel, MoE_LAYER_INDICES

    # Override MoE indices to match our 4-layer config: layers 0 and 3
    import src.modeling_hlomoe as _mod
    original_indices = _mod.MoE_LAYER_INDICES
    original_n_experts = _mod.OLMOE_N_EXPERTS
    original_top_k = _mod.OLMOE_TOP_K
    original_intermediate = _mod.OLMOE_INTERMEDIATE

    _mod.MoE_LAYER_INDICES = {0, 3}
    _mod.OLMOE_N_EXPERTS = 8
    _mod.OLMOE_TOP_K = 2
    _mod.OLMOE_INTERMEDIATE = 32

    try:
        # Build fake expert weights: {olmoe_layer_idx: {expert_idx: {gate_proj, up_proj, down_proj}}}
        H, I = 64, 32
        experts = {}
        for olmoe_idx in range(2):  # 2 MoE layers
            experts[olmoe_idx] = {}
            for e in range(8):
                experts[olmoe_idx][e] = {
                    "gate_proj": torch.randn(I, H) * 0.02,
                    "up_proj": torch.randn(I, H) * 0.02,
                    "down_proj": torch.randn(H, I) * 0.02,
                }

        ouro = MiniOuroModel()

        # Patch from_pretrained_components to skip the research.ouro import
        original_init = HLoMoEModel.__init__

        def patched_init(self, ouro_model, n_moe_layers=16):
            nn.Module.__init__(self)
            self.config = ouro_model.model.config
            self.embed_tokens = ouro_model.model.embed_tokens
            self.norm = ouro_model.model.norm
            self.rotary_emb = ouro_model.model.rotary_emb
            self.early_exit_gate = ouro_model.model.early_exit_gate
            self.lm_head = ouro_model.lm_head
            self.total_ut_steps = ouro_model.model.total_ut_steps
            self.n_moe_layers = n_moe_layers
            self.moe_layer_indices = sorted(_mod.MoE_LAYER_INDICES)
            # Use a dummy cache class that's just an object
            self._utc_class = dict  # won't be used since use_cache=False
            self.layers = ouro_model.model.layers

        HLoMoEModel.__init__ = patched_init
        try:
            model = HLoMoEModel.from_pretrained_components(ouro, experts)
        finally:
            HLoMoEModel.__init__ = original_init

        return model
    finally:
        _mod.MoE_LAYER_INDICES = original_indices
        _mod.OLMOE_N_EXPERTS = original_n_experts
        _mod.OLMOE_TOP_K = original_top_k
        _mod.OLMOE_INTERMEDIATE = original_intermediate


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_router_dtype():
    """Router handles bfloat16 input without error."""
    from src.router import RMoERouter, RMoEState

    router = RMoERouter(hidden_size=64, n_experts=8, gru_hidden=32, total_ut_steps=2)
    state = RMoEState(n_moe_layers=2)
    x = torch.randn(2, 16, 64, dtype=torch.bfloat16)

    for ut in range(2):
        logits, new_state = router(x, state[0], ut)
        state[0] = new_state

    assert logits.dtype == torch.bfloat16, f"Router logits should be bfloat16, got {logits.dtype}"
    assert new_state.dtype == torch.float32, f"GRU state should be float32, got {new_state.dtype}"
    assert logits.shape == (2, 16, 8)
    print("  [PASS] router dtype")


def test_moe_block():
    """HLoMoESparseMoE forward pass with tiny dimensions."""
    import src.modeling_hlomoe as _mod
    orig_n = _mod.OLMOE_N_EXPERTS
    orig_k = _mod.OLMOE_TOP_K
    orig_i = _mod.OLMOE_INTERMEDIATE
    _mod.OLMOE_N_EXPERTS = 8
    _mod.OLMOE_TOP_K = 2
    _mod.OLMOE_INTERMEDIATE = 32

    try:
        from src.modeling_hlomoe import HLoMoESparseMoE
        from src.router import RMoEState

        moe = HLoMoESparseMoE(
            hidden_size=64, n_experts=8, top_k=2,
            intermediate_size=32, total_ut_steps=2, moe_layer_idx=0
        )
        state = RMoEState(n_moe_layers=2)
        x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
        # Only cast the expert MLPs to bfloat16 — router GRU must stay float32
        # (mirrors from_pretrained_components behavior)
        for expert in moe.experts:
            expert.to(torch.bfloat16)
        moe.shared_expert.to(torch.bfloat16)

        for ut in range(2):
            out, entropy, state = moe(x, current_ut=ut, rmoe_state=state)

        assert out.shape == x.shape, f"MoE output shape mismatch: {out.shape}"
        assert torch.isfinite(out).all(), "MoE output contains NaN/Inf"
        assert entropy.item() > 0, "Router entropy should be positive"
        print("  [PASS] moe block")
    finally:
        _mod.OLMOE_N_EXPERTS = orig_n
        _mod.OLMOE_TOP_K = orig_k
        _mod.OLMOE_INTERMEDIATE = orig_i


def test_full_forward():
    """Full HLoMoEModel forward pass with mini model."""
    model = build_mini_hlomoe()
    model.eval()

    B, S = 2, 16
    input_ids = torch.randint(0, 256, (B, S))

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)

    logits = out["logits"]
    assert logits.shape == (B, S, 256), f"Bad logits shape: {logits.shape}"
    assert torch.isfinite(logits).all(), "Logits contain NaN/Inf"

    hidden_states_list = out["hidden_states_list"]
    assert len(hidden_states_list) == 2, f"Expected 2 loop passes, got {len(hidden_states_list)}"

    diffs = []
    for i in range(1, len(hidden_states_list)):
        d = (hidden_states_list[i] - hidden_states_list[i - 1]).abs().mean().item()
        diffs.append(d)
    assert all(d > 0 for d in diffs), f"Hidden states not changing across loops: {diffs}"

    print(f"  [PASS] full forward — logits {logits.shape}, loop diffs {[f'{d:.4f}' for d in diffs]}")


def main():
    print("HLoMoE Mini Forward Pass Tests")
    print("=" * 40)
    test_router_dtype()
    test_moe_block()
    test_full_forward()
    print("=" * 40)
    print("All tests PASSED")


if __name__ == "__main__":
    main()
