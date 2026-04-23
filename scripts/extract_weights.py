"""
Weight extraction script for HLoMoE.

Downloads (or loads from local cache) Ouro-2.6B and OLMoE-1B-7B-0924,
verifies dimension compatibility, and saves the extracted expert weights
to checkpoints/olmoe_experts.pt for use in the hybrid model.

Ouro weights stay in HF format — we load them directly via transformers.
Only OLMoE expert weights need extraction since their key names don't match.

Run from hlomoe/ directory:
  python scripts/extract_weights.py

Output:
  checkpoints/olmoe_experts.pt  — dict of expert weights by (layer_idx, expert_idx)
  checkpoints/ouro_shapes.json  — verified shape table
"""

import sys
import os
import json
import torch
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT.parent))  # makes research/ importable

CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

OURO_MODEL_ID = "ByteDance/Ouro-2.6B"
OLMOE_MODEL_ID = "allenai/OLMoE-1B-7B-0924"

# Ouro layers that become MoE (every 3rd, 0-indexed)
MOE_LAYER_INDICES = set(range(0, 48, 3))  # 0, 3, 6, ..., 45
N_OLMOE_LAYERS = 16  # OLMoE has 16 MoE layers
N_EXPERTS = 64


def verify_ouro_dimensions(model_state: dict) -> dict:
    """Pull key tensors and verify expected shapes."""
    shapes = {}

    # Embedding
    embed = model_state.get("model.embed_tokens.weight")
    if embed is not None:
        shapes["embed_tokens"] = list(embed.shape)
        assert embed.shape[1] == 2048, f"embed hidden_size mismatch: {embed.shape[1]}"

    # First layer attention
    q_proj = model_state.get("model.layers.0.self_attn.q_proj.weight")
    if q_proj is not None:
        shapes["layer0_q_proj"] = list(q_proj.shape)
        assert q_proj.shape[1] == 2048, f"attention hidden_size mismatch: {q_proj.shape[1]}"

    # Dense FFN (layer 1 is dense)
    gate = model_state.get("model.layers.1.mlp.gate_proj.weight")
    if gate is not None:
        shapes["layer1_dense_gate"] = list(gate.shape)
        assert gate.shape[0] == 5632, f"Ouro intermediate_size should be 5632, got {gate.shape[0]}"

    print("Ouro-2.6B verified:")
    for k, v in shapes.items():
        print(f"  {k}: {v}")

    return shapes


def extract_olmoe_experts(olmoe_state: dict) -> dict:
    """
    Extract expert weights from OLMoE state dict.

    OLMoE key format:
      model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight
      model.layers.{layer}.mlp.experts.{expert}.up_proj.weight
      model.layers.{layer}.mlp.experts.{expert}.down_proj.weight

    Returns:
      {olmoe_layer_idx: {expert_idx: {"gate_proj": T, "up_proj": T, "down_proj": T}}}
    """
    experts = {}

    for key, tensor in olmoe_state.items():
        # Parse keys like "model.layers.0.mlp.experts.0.gate_proj.weight"
        parts = key.split(".")
        if len(parts) < 7:
            continue
        if parts[0] != "model" or parts[1] != "layers":
            continue
        if "experts" not in parts:
            continue

        try:
            layer_idx = int(parts[2])
            expert_keyword_pos = parts.index("experts")
            expert_idx = int(parts[expert_keyword_pos + 1])
            proj_name = parts[expert_keyword_pos + 2]  # gate_proj / up_proj / down_proj
        except (ValueError, IndexError):
            continue

        if proj_name not in ("gate_proj", "up_proj", "down_proj"):
            continue
        if parts[-1] != "weight":
            continue

        if layer_idx not in experts:
            experts[layer_idx] = {}
        if expert_idx not in experts[layer_idx]:
            experts[layer_idx][expert_idx] = {}

        experts[layer_idx][expert_idx][proj_name] = tensor.clone()

    return experts


def verify_olmoe_dimensions(experts: dict):
    """Verify OLMoE expert shapes."""
    print(f"\nOLMoE-1B-7B-0924 extracted: {len(experts)} layers")
    for layer_idx in sorted(experts.keys()):
        layer = experts[layer_idx]
        print(f"  Layer {layer_idx}: {len(layer)} experts")
        if layer_idx == 0 and 0 in layer:
            e0 = layer[0]
            print(f"    Expert 0 gate_proj: {list(e0['gate_proj'].shape)}")
            print(f"    Expert 0 up_proj:   {list(e0['up_proj'].shape)}")
            print(f"    Expert 0 down_proj: {list(e0['down_proj'].shape)}")
            # OLMoE: intermediate=1024, hidden=2048
            assert e0["gate_proj"].shape == (1024, 2048), f"Expected (1024, 2048), got {e0['gate_proj'].shape}"
            assert e0["down_proj"].shape == (2048, 1024), f"Expected (2048, 1024), got {e0['down_proj'].shape}"
            print("    Shapes verified.")
        break


def main():
    from transformers import AutoModelForCausalLM, AutoConfig
    from huggingface_hub import snapshot_download

    print("=" * 60)
    print("HLoMoE Weight Extraction")
    print("=" * 60)

    # --- Step 1: Ouro-2.6B ---
    print(f"\n[1/3] Loading Ouro-2.6B ({OURO_MODEL_ID})...")
    ouro_config = AutoConfig.from_pretrained(OURO_MODEL_ID, trust_remote_code=True)
    print(f"  num_hidden_layers: {ouro_config.num_hidden_layers}")  # expect 48
    print(f"  hidden_size: {ouro_config.hidden_size}")              # expect 2048
    print(f"  total_ut_steps: {getattr(ouro_config, 'total_ut_steps', 'N/A')}")  # expect 4

    # Load state dict without moving full model to GPU (saves VRAM during extraction)
    print("  Loading weights (float16)...")
    ouro_model = AutoModelForCausalLM.from_pretrained(
        OURO_MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    ouro_shapes = verify_ouro_dimensions(ouro_model.state_dict())

    # Save verified shape table
    with open(CHECKPOINT_DIR / "ouro_shapes.json", "w") as f:
        json.dump(ouro_shapes, f, indent=2)
    print(f"  Shapes saved to {CHECKPOINT_DIR / 'ouro_shapes.json'}")

    del ouro_model  # free RAM before loading OLMoE
    import gc
    gc.collect()

    # --- Step 2: OLMoE-1B-7B-0924 ---
    print(f"\n[2/3] Loading OLMoE experts ({OLMOE_MODEL_ID})...")
    print("  Loading weights (float16)...")
    olmoe_model = AutoModelForCausalLM.from_pretrained(
        OLMOE_MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="cpu",
    )

    print("  Extracting expert weights...")
    experts = extract_olmoe_experts(olmoe_model.state_dict())
    verify_olmoe_dimensions(experts)

    assert len(experts) == N_OLMOE_LAYERS, f"Expected {N_OLMOE_LAYERS} MoE layers, got {len(experts)}"
    for layer_idx in experts:
        assert len(experts[layer_idx]) == N_EXPERTS, (
            f"Layer {layer_idx}: expected {N_EXPERTS} experts, got {len(experts[layer_idx])}"
        )

    del olmoe_model
    gc.collect()

    # --- Step 3: Save ---
    out_path = CHECKPOINT_DIR / "olmoe_experts.pt"
    print(f"\n[3/3] Saving expert weights to {out_path}...")

    # Convert to dict format expected by HLoMoEModel.from_pretrained_components
    # {olmoe_layer_idx: {expert_idx: {gate_proj, up_proj, down_proj}}}
    torch.save(experts, out_path)

    size_gb = out_path.stat().st_size / 1e9
    print(f"  Saved. Size: {size_gb:.2f} GB")

    # Size check: 16 layers × 64 experts × 3 matrices × (1024×2048 + 2048×1024 + 1024×2048) × 2 bytes
    # ≈ 16 × 64 × 3 × ~4.2M params × 2 bytes ≈ ~1.3 GB expected
    print("\nDone. Expert weights ready for HLoMoE assembly.")
    print(f"  Layer mapping (OLMoE→Ouro): 0→0, 1→3, 2→6, ..., 15→45")
    print(f"  Run scripts/verify_forward.py next.")


if __name__ == "__main__":
    main()
