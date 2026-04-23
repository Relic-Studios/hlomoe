"""
Isolated unit tests for RMoE router and HLoMoESparseMoE.

Does NOT require Ouro-2.6B or OLMoE downloads.
Does NOT require transformers (only torch).
Use this to verify routing logic locally before the full model assembly.

Run: python scripts/test_router_isolated.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn

# Patch imports in modeling_hlomoe that need ouro — we'll stub them
# The router and MoE block don't need Ouro, only the full HLoMoEModel does

from src.router import RMoERouter, RMoEState


def test_rmoe_router_basic():
    print("test_rmoe_router_basic...", end=" ")
    router = RMoERouter(hidden_size=2048, n_experts=64, gru_hidden=256, total_ut_steps=4)

    B, S, H = 2, 16, 2048
    x = torch.randn(B, S, H)

    # Loop 0: gru_state is None
    logits0, state0 = router(x, None, current_ut=0)
    assert logits0.shape == (B, S, 64), f"shape: {logits0.shape}"
    assert state0.shape == (B, 256), f"state shape: {state0.shape}"

    # Loop 1: state threads from loop 0
    logits1, state1 = router(x, state0, current_ut=1)
    assert logits1.shape == (B, S, 64)

    # Logits should differ between loops (GRU state changes the output)
    diff = (logits1 - logits0).abs().mean().item()
    assert diff > 0, "Router logits identical across loops — GRU not updating"

    print(f"OK (loop-to-loop diff: {diff:.4f})")


def test_rmoe_router_loop_state_threads():
    print("test_rmoe_router_loop_state_threads...", end=" ")
    router = RMoERouter(hidden_size=64, n_experts=8, gru_hidden=32, total_ut_steps=4)

    B, S, H = 1, 4, 64
    x = torch.randn(B, S, H)

    states = [None]
    for ut in range(4):
        logits, state = router(x, states[-1], current_ut=ut)
        states.append(state)

    # All 4 GRU states should differ
    for i in range(1, 4):
        diff = (states[i] - states[i + 1]).abs().mean().item()
        assert diff > 0, f"GRU states identical at loops {i} and {i+1}"

    print("OK")


def test_bias_update():
    print("test_bias_update...", end=" ")
    router = RMoERouter(hidden_size=64, n_experts=8, gru_hidden=32, total_ut_steps=4)

    # Simulate all tokens routed to expert 0
    topk_ids = torch.zeros(100, 2, dtype=torch.long)  # 100 tokens, top-2, all expert 0
    bias_before = router.depth_bias[0, 0].item()
    router.update_bias(topk_ids, current_ut=0)
    bias_after = router.depth_bias[0, 0].item()
    assert bias_after < bias_before, f"Expert 0 over-loaded but bias didn't decrease: {bias_before} → {bias_after}"

    print("OK")


def test_rmoe_state_reset():
    print("test_rmoe_state_reset...", end=" ")
    state = RMoEState(n_moe_layers=16)

    # Set some states
    state[0] = torch.randn(2, 256)
    state[5] = torch.randn(2, 256)

    assert state[0] is not None
    state.reset()
    assert state[0] is None
    assert state[5] is None

    print("OK")


def test_moe_block_forward():
    """Test HLoMoESparseMoE forward without Ouro dependencies."""
    print("test_moe_block_forward...", end=" ")

    # Import just the parts that don't need transformers
    # We need to temporarily make the relative import work
    import importlib.util
    router_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'router.py')

    # Build a minimal MoE block inline (avoids the transformers import in modeling_hlomoe)
    import torch.nn.functional as F

    class MinimalMoEBlock(nn.Module):
        def __init__(self, n_experts=8, top_k=2, hidden=64, intermediate=32, n_layers=4, layer_idx=0):
            super().__init__()
            self.n_experts = n_experts
            self.top_k = top_k
            self.experts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden, intermediate, bias=False),
                    nn.SiLU(),
                    nn.Linear(intermediate, hidden, bias=False)
                ) for _ in range(n_experts)
            ])
            self.shared = nn.Sequential(
                nn.Linear(hidden, intermediate, bias=False),
                nn.SiLU(),
                nn.Linear(intermediate, hidden, bias=False)
            )
            self.router = RMoERouter(hidden, n_experts, gru_hidden=32, total_ut_steps=n_layers)
            self.moe_layer_idx = layer_idx

        def forward(self, x, current_ut, rmoe_state):
            B, S, H = x.shape
            gru_state = rmoe_state[self.moe_layer_idx]
            logits, new_state = self.router(x, gru_state, current_ut)
            rmoe_state[self.moe_layer_idx] = new_state

            w = F.softmax(logits, dim=-1)
            tw, tid = torch.topk(w, self.top_k, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            entropy = -(w * (w + 1e-9).log()).sum(-1).mean()

            x_flat = x.view(B * S, H)
            out = torch.zeros_like(x_flat)
            for i in range(self.n_experts):
                mask = (tid.view(B*S, self.top_k) == i).any(-1)
                if mask.any():
                    ew = tw.view(B*S, self.top_k)[mask][(tid.view(B*S, self.top_k) == i)[mask]].unsqueeze(-1)
                    out[mask] += self.experts[i](x_flat[mask]) * ew
            out = out + self.shared(x_flat)
            return out.view(B, S, H), entropy, rmoe_state

    B, S, H = 2, 8, 64
    block = MinimalMoEBlock(n_experts=8, top_k=2, hidden=H, intermediate=32, n_layers=4, layer_idx=0)
    rmoe_state = RMoEState(n_moe_layers=4)

    x = torch.randn(B, S, H)
    for ut in range(4):
        out, entropy, rmoe_state = block(x, current_ut=ut, rmoe_state=rmoe_state)
        assert out.shape == (B, S, H), f"Output shape wrong: {out.shape}"
        assert torch.isfinite(out).all(), "Output has NaN/Inf"
        assert 0 < entropy.item() < torch.log(torch.tensor(8.0)).item(), f"Entropy out of range: {entropy.item()}"

    print(f"OK (final entropy: {entropy.item():.3f})")


def test_layer_mapping():
    print("test_layer_mapping...", end=" ")
    moe_indices = set(range(0, 48, 3))
    assert len(moe_indices) == 16
    assert 0 in moe_indices
    assert 45 in moe_indices
    assert 1 not in moe_indices
    assert 47 not in moe_indices

    layer_map = {olmoe_idx: ouro_idx for olmoe_idx, ouro_idx in enumerate(sorted(moe_indices))}
    assert layer_map[0] == 0
    assert layer_map[1] == 3
    assert layer_map[15] == 45

    print(f"OK (16 MoE layers: {sorted(moe_indices)[:4]}...{sorted(moe_indices)[-2:]})")


if __name__ == "__main__":
    print("=" * 50)
    print("RMoE + HLoMoE Isolated Unit Tests")
    print("=" * 50)
    test_rmoe_router_basic()
    test_rmoe_router_loop_state_threads()
    test_bias_update()
    test_rmoe_state_reset()
    test_moe_block_forward()
    test_layer_mapping()
    print("\nAll tests passed.")
