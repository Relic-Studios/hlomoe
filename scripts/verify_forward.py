"""
Forward pass verification for HLoMoE.

Assembles the hybrid model from:
  - Ouro-2.6B (attention + norms + embeddings)
  - checkpoints/olmoe_experts.pt (16 layers × 64 experts)

Runs a forward pass on dummy input and verifies:
  1. Output shape is correct
  2. Logits are finite (no NaN/Inf)
  3. Router entropy is meaningful (not zero, not max)
  4. All 4 loop passes produce distinct hidden states
  5. MoE layers are in the right positions

Run from hlomoe/ directory:
  python scripts/verify_forward.py [--device cpu|cuda]
"""

import sys
import os
import argparse
import torch
from pathlib import Path

ROOT = Path(__file__).parent.parent
DIDYMUS_ROOT = ROOT.parent / "didymus"
sys.path.insert(0, str(DIDYMUS_ROOT))  # makes research.ouro importable

CHECKPOINT_DIR = ROOT / "checkpoints"


def check_ouro_import():
    """Verify research.ouro package is importable with transformers==4.54.1."""
    try:
        from research.ouro.modeling_ouro import (
            OuroAttention, OuroRMSNorm, OuroRotaryEmbedding, UniversalTransformerCache
        )
        from research.ouro.configuration_ouro import OuroConfig
        print("research.ouro imports OK")
        return True
    except ImportError as e:
        print(f"Import error: {e}")
        print("Make sure transformers==4.54.1 is installed: pip install transformers==4.54.1")
        return False


def load_ouro(device: str):
    from transformers import AutoModelForCausalLM
    print("Loading Ouro-2.6B...")
    model = AutoModelForCausalLM.from_pretrained(
        "ByteDance/Ouro-2.6B",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()
    print(f"  {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params loaded")
    return model


def load_experts(device: str) -> dict:
    path = CHECKPOINT_DIR / "olmoe_experts.pt"
    if not path.exists():
        print(f"Expert weights not found at {path}")
        print("Run scripts/extract_weights.py first.")
        sys.exit(1)
    print(f"Loading OLMoE experts from {path}...")
    experts = torch.load(path, map_location=device)
    print(f"  {len(experts)} MoE layers loaded")
    return experts


def run_smoke_test(model, device: str):
    """Run a small batch through the model and check outputs."""
    print("\nRunning smoke test...")

    batch_size, seq_len = 2, 32
    input_ids = torch.randint(0, 49152, (batch_size, seq_len), device=device)

    with torch.no_grad():
        out = model(input_ids=input_ids)

    logits = out["logits"]
    print(f"  logits shape: {logits.shape}")
    assert logits.shape == (batch_size, seq_len, 49152), f"Unexpected shape: {logits.shape}"

    assert torch.isfinite(logits).all(), "Logits contain NaN or Inf!"
    print("  logits: finite")

    # Loop hidden states should differ (model is processing something)
    hidden_states_list = out["hidden_states_list"]
    print(f"  loop passes: {len(hidden_states_list)}")
    assert len(hidden_states_list) == 4, f"Expected 4 loop passes, got {len(hidden_states_list)}"

    diffs = []
    for i in range(1, len(hidden_states_list)):
        diff = (hidden_states_list[i] - hidden_states_list[i - 1]).abs().mean().item()
        diffs.append(diff)
    print(f"  loop-to-loop diffs (should be >0): {[f'{d:.4f}' for d in diffs]}")
    assert all(d > 0 for d in diffs), "Hidden states are identical across loops — something is wrong"
    print("  hidden states changing across loops")

    # Router entropy checks
    entropy_per_loop = out.get("entropy_per_loop", [])
    if entropy_per_loop:
        entropies = [e.item() for e in entropy_per_loop]
        print(f"  router entropy per loop: {[f'{e:.3f}' for e in entropies]}")
        max_entropy = torch.log(torch.tensor(64.0)).item()  # log(n_experts)
        for e in entropies:
            assert 0 < e < max_entropy, f"Entropy {e:.3f} out of expected range (0, {max_entropy:.3f})"
        print("  router entropy in valid range")

    # Gate outputs
    gate_list = out.get("gate_list", [])
    print(f"  early exit gates: {len(gate_list)} (one per loop)")

    print("\nSmoke test PASSED")


def check_layer_types(model):
    """Print which layers are MoE vs dense."""
    from src.modeling_hlomoe import HLoMoEDecoderLayer, MoE_LAYER_INDICES as MOE_LAYER_INDICES

    moe_found = []
    dense_found = []
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, HLoMoEDecoderLayer):
            moe_found.append(idx)
        else:
            dense_found.append(idx)

    print(f"\nLayer type distribution:")
    print(f"  MoE layers ({len(moe_found)}): {moe_found}")
    print(f"  Dense layers ({len(dense_found)}): count={len(dense_found)}")

    expected = sorted(MOE_LAYER_INDICES)
    assert moe_found == expected, f"MoE positions wrong! Expected {expected}, got {moe_found}"
    print("  Layer positions correct")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--skip-import-check", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("HLoMoE Forward Pass Verification")
    print("=" * 60)

    if not args.skip_import_check:
        if not check_ouro_import():
            sys.exit(1)

    sys.path.insert(0, str(ROOT))  # makes `src` package importable
    from src.modeling_hlomoe import HLoMoEModel

    ouro_model = load_ouro(args.device)
    experts = load_experts(args.device)

    print("\nAssembling HLoMoE...")
    hlomoe = HLoMoEModel.from_pretrained_components(ouro_model, experts)
    hlomoe.to(args.device)
    hlomoe.eval()

    total_params = sum(p.numel() for p in hlomoe.parameters()) / 1e9
    trainable_params = sum(p.numel() for p in hlomoe.parameters() if p.requires_grad) / 1e9
    print(f"  Total params: {total_params:.2f}B")
    print(f"  Trainable params (before freezing): {trainable_params:.2f}B")

    check_layer_types(hlomoe)
    run_smoke_test(hlomoe, args.device)

    # Save assembled model config
    out_path = CHECKPOINT_DIR / "hlomoe_assembled.pt"
    print(f"\nSaving assembled model state dict to {out_path}...")
    torch.save(hlomoe.state_dict(), out_path)
    print(f"  Saved ({out_path.stat().st_size / 1e9:.1f} GB)")

    print("\n" + "=" * 60)
    print("Week 1 verification complete.")
    print("Next: implement Phase 1 training (router only, frozen Ouro+OLMoE weights)")
    print("=" * 60)


if __name__ == "__main__":
    main()
