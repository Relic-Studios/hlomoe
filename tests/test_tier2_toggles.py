"""
Tier 2 toggle tests — verifies the patches applied on the `tier2` branch
behave as intended. CPU-only, <3s.

Covers:
  - random_routing=True replaces router output (no gradient reaches router)
  - use_shared_expert=False keeps the shared expert inert (zero grad)
  - use_shared_expert=True restores a nonzero grad on the shared expert
  - training_bias_update default is True, depth_bias mutates during training

Run from hlomoe/ directory:
  python -m pytest tests/test_tier2_toggles.py -v
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.modeling_hlomoe import HLoMoESparseMoE
from src.router import RMoEState


def _make_block():
    return HLoMoESparseMoE(
        hidden_size=64,
        n_experts=8,
        top_k=2,
        intermediate_size=32,
        total_ut_steps=2,
        moe_layer_idx=0,
    )


def test_random_routing_blocks_router_grad():
    """With random_routing=True, the router must receive no gradient."""
    moe = _make_block()
    moe.random_routing = True
    moe.train()
    state = RMoEState(n_moe_layers=1)

    x = torch.randn(2, 8, 64, requires_grad=False)
    out, _, _ = moe(x, current_ut=0, rmoe_state=state)
    out.sum().backward()

    router_grads = [
        p.grad for p in moe.router.parameters() if p.grad is not None
    ]
    # Either no grad accumulated, or accumulated grads are exactly zero.
    if router_grads:
        total = sum(g.abs().sum().item() for g in router_grads)
        assert total == 0.0, f"router received nonzero grad under random_routing: {total}"
    print("  [PASS] random_routing blocks router grad")


def test_shared_expert_gated_off_by_default():
    """use_shared_expert=False (default): shared expert sees zero grad."""
    moe = _make_block()
    assert moe.use_shared_expert is False, "default must be False"
    moe.train()
    state = RMoEState(n_moe_layers=1)

    x = torch.randn(2, 8, 64)
    out, _, _ = moe(x, current_ut=0, rmoe_state=state)
    out.sum().backward()

    shared_grads = [
        p.grad for p in moe.shared_expert.parameters() if p.grad is not None
    ]
    if shared_grads:
        total = sum(g.abs().sum().item() for g in shared_grads)
        assert total == 0.0, f"shared_expert got grad while gated off: {total}"
    print("  [PASS] shared expert gated off by default")


def test_shared_expert_on_receives_grad():
    """With use_shared_expert=True, shared expert params must receive gradient."""
    moe = _make_block()
    moe.use_shared_expert = True
    moe.train()
    state = RMoEState(n_moe_layers=1)

    x = torch.randn(2, 8, 64)
    out, _, _ = moe(x, current_ut=0, rmoe_state=state)
    out.sum().backward()

    total = sum(
        p.grad.abs().sum().item()
        for p in moe.shared_expert.parameters()
        if p.grad is not None
    )
    assert total > 0.0, "shared_expert must receive nonzero grad when enabled"
    print("  [PASS] shared expert grad flows when enabled")


def test_bias_update_default_true():
    """Default training_bias_update=True: depth_bias mutates during training."""
    moe = _make_block()
    moe.train()
    state = RMoEState(n_moe_layers=1)

    before = moe.router.depth_bias.clone()
    x = torch.randn(2, 8, 64)
    # Call with defaults — no explicit training_bias_update arg.
    for _ in range(5):
        _, _, state = moe(x, current_ut=0, rmoe_state=state)

    after = moe.router.depth_bias
    diff = (after - before).abs().sum().item()
    assert diff > 0.0, (
        "depth_bias did not change — training_bias_update default may still be False"
    )
    print("  [PASS] bias update default is active")


if __name__ == "__main__":
    test_random_routing_blocks_router_grad()
    test_shared_expert_gated_off_by_default()
    test_shared_expert_on_receives_grad()
    test_bias_update_default_true()
    print("All Tier 2 toggle tests passed.")
