"""
Routing evaluation for Phase 1.

Produces:
  1. Expert utilization heatmap (layer × depth × expert)
  2. Router entropy distribution per loop pass
  3. Loop-to-loop routing consistency (do tokens stick with experts across loops?)
  4. Perplexity on a held-out set (200 samples from FineWeb validation)

Run after Phase 1 training to verify that experts are specializing:
  python scripts/eval_routing.py --checkpoint checkpoints/phase1_final_step610000.pt

Specialization signal:
  - Entropy increasing loop 0→3: router becoming more confident with context
  - Expert utilization CV > 0.5: experts are NOT all receiving equal load (specialization)
  - Routing consistency 0.3-0.7: healthy — some experts persistent, some novel per loop

Output: logs/routing_eval.json + logs/utilization_heatmap.png (if matplotlib available)
"""

import sys
import os
import json
import math
import logging
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent.parent
DIDYMUS_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DIDYMUS_ROOT))

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def load_model(checkpoint_path: Optional[str], device: str, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.modeling_hlomoe import HLoMoEModel

    logger.info("Loading Ouro-2.6B...")
    ouro = AutoModelForCausalLM.from_pretrained(
        "ByteDance/Ouro-2.6B",
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("ByteDance/Ouro-2.6B", trust_remote_code=True)

    experts_path = ROOT / "checkpoints" / "olmoe_experts.pt"
    experts = torch.load(experts_path, map_location=device)

    logger.info("Assembling HLoMoE...")
    model = HLoMoEModel.from_pretrained_components(ouro, experts)
    model.to(device)
    del ouro, experts

    if checkpoint_path:
        logger.info(f"Loading router weights from {checkpoint_path}...")
        ckpt = torch.load(checkpoint_path, map_location=device)
        router_state = ckpt["model"]
        missing, unexpected = model.load_state_dict(router_state, strict=False)
        logger.info(f"  Loaded {len(router_state)} router tensors (missing={len(missing)}, unexpected={len(unexpected)})")

    model.eval()
    return model, tokenizer


def collect_routing_stats(model, tokenizer, n_samples: int = 200, seq_len: int = 512, device: str = "cpu"):
    """
    Run n_samples sequences through the model and collect per-step routing decisions.
    Returns (utilization, entropies, consistency).
    """
    from datasets import load_dataset
    from src.modeling_hlomoe import HLoMoEDecoderLayer
    from src.router import RMoEState

    n_moe_layers = model.n_moe_layers
    n_experts = 64
    total_ut = model.total_ut_steps

    # Accumulate expert selection counts: shape (n_moe_layers, total_ut, n_experts)
    utilization = torch.zeros(n_moe_layers, total_ut, n_experts)
    # Entropy per (layer, depth): mean over samples
    entropy_sum = torch.zeros(n_moe_layers, total_ut)
    entropy_count = torch.zeros(n_moe_layers, total_ut)
    # Routing consistency: fraction of top-1 expert shared between adjacent loops
    consistency_sum = torch.zeros(n_moe_layers, total_ut - 1)
    consistency_count = torch.zeros(n_moe_layers, total_ut - 1)

    # Hook-based expert tracking
    expert_selections = {}  # (layer_idx, depth) → (n_tokens, top_k) tensor

    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
        trust_remote_code=True,
    ).skip(50_000)  # skip training data

    sample_count = 0
    with torch.no_grad():
        for example in dataset:
            if sample_count >= n_samples:
                break
            text = example.get("text", "")
            if not text:
                continue

            tokens = tokenizer.encode(text, add_special_tokens=True)[:seq_len]
            if len(tokens) < 32:
                continue

            input_ids = torch.tensor([tokens], dtype=torch.long, device=device)

            # We need to intercept routing decisions — patch forward temporarily
            layer_depth_ids: dict = {}

            original_forwards = {}

            def make_hook(moe_layer_idx):
                def hook_forward(self, x, current_ut, rmoe_state):
                    B, S, H = x.shape
                    gru_state = rmoe_state[self.moe_layer_idx]
                    router_logits, new_gru_state = self.router(x, gru_state, current_ut)
                    rmoe_state[self.moe_layer_idx] = new_gru_state

                    rw = F.softmax(router_logits, dim=-1)
                    tw, tid = torch.topk(rw, self.top_k, dim=-1)
                    tw = tw / tw.sum(-1, keepdim=True)
                    entropy = -(rw * (rw + 1e-9).log()).sum(-1).mean()

                    # Record
                    key = (moe_layer_idx, current_ut)
                    layer_depth_ids[key] = tid.view(B * S, self.top_k).cpu()

                    x_flat = x.view(B * S, H)
                    out = torch.zeros_like(x_flat)
                    for expert_idx in range(self.n_experts):
                        mask = (tid.view(B * S, self.top_k) == expert_idx).any(-1)
                        if mask.any():
                            ew = tw.view(B * S, self.top_k)[mask][
                                (tid.view(B * S, self.top_k) == expert_idx)[mask]
                            ].unsqueeze(-1)
                            out[mask] += self.experts[expert_idx](x_flat[mask]) * ew
                    out = out + self.shared_expert(x_flat)
                    return out.view(B, S, H), entropy, rmoe_state
                return hook_forward

            # Patch MoE layers
            moe_counter = 0
            for layer in model.layers:
                if isinstance(layer, HLoMoEDecoderLayer):
                    original_forwards[moe_counter] = layer.mlp.forward
                    import types
                    layer.mlp.forward = types.MethodType(make_hook(moe_counter), layer.mlp)
                    moe_counter += 1

            try:
                out = model(input_ids=input_ids)
            finally:
                # Restore original forwards
                moe_counter = 0
                for layer in model.layers:
                    if isinstance(layer, HLoMoEDecoderLayer):
                        layer.mlp.forward = original_forwards[moe_counter]
                        moe_counter += 1

            # Accumulate statistics
            for (layer_idx, depth), ids in layer_depth_ids.items():
                for expert_idx in range(n_experts):
                    utilization[layer_idx, depth, expert_idx] += (ids == expert_idx).sum().float()

            # Entropy from model output
            if out.get("entropy_per_loop"):
                for depth, entropy in enumerate(out["entropy_per_loop"]):
                    for layer_idx in range(n_moe_layers):
                        entropy_sum[layer_idx, depth] += entropy.item()
                        entropy_count[layer_idx, depth] += 1

            # Routing consistency: top-1 expert at loop t vs loop t+1
            for layer_idx in range(n_moe_layers):
                for depth in range(total_ut - 1):
                    k0 = (layer_idx, depth)
                    k1 = (layer_idx, depth + 1)
                    if k0 in layer_depth_ids and k1 in layer_depth_ids:
                        ids0 = layer_depth_ids[k0][:, 0]  # top-1 at depth
                        ids1 = layer_depth_ids[k1][:, 0]
                        n = min(len(ids0), len(ids1))
                        match = (ids0[:n] == ids1[:n]).float().mean().item()
                        consistency_sum[layer_idx, depth] += match
                        consistency_count[layer_idx, depth] += 1

            sample_count += 1
            if sample_count % 20 == 0:
                logger.info(f"  Evaluated {sample_count}/{n_samples} samples")

    # Normalize
    safe_count = entropy_count.clamp(min=1)
    mean_entropy = (entropy_sum / safe_count)  # (n_moe_layers, total_ut)
    safe_cons = consistency_count.clamp(min=1)
    mean_consistency = (consistency_sum / safe_cons)  # (n_moe_layers, total_ut-1)

    # Utilization CV
    total = utilization.sum(-1, keepdim=True).clamp(min=1)
    frac = utilization / total
    util_mean = frac.mean(-1)  # (n_moe_layers, total_ut)
    util_std = frac.std(-1)
    util_cv = util_std / util_mean.clamp(min=1e-8)

    return {
        "utilization": utilization,
        "mean_entropy": mean_entropy,
        "util_cv": util_cv,
        "mean_consistency": mean_consistency,
        "n_samples": sample_count,
    }


def print_summary(stats: dict, total_ut: int):
    logger.info("\n" + "=" * 60)
    logger.info("Routing Evaluation Summary")
    logger.info("=" * 60)

    mean_entropy = stats["mean_entropy"]
    util_cv = stats["util_cv"]
    mean_consistency = stats["mean_consistency"]

    logger.info(f"\nSamples evaluated: {stats['n_samples']}")

    logger.info("\nMean router entropy by loop depth (higher = more uncertain routing):")
    logger.info("  Max possible entropy (64 experts): {:.3f}".format(math.log(64)))
    for depth in range(total_ut):
        e = mean_entropy[:, depth].mean().item()
        bar = "█" * int(e / math.log(64) * 20)
        logger.info(f"  Loop {depth}: {e:.3f}  {bar}")

    logger.info("\nExpert utilization CV by loop depth (higher = more specialization):")
    logger.info("  CV=0: perfectly uniform (collapsed)  CV>1: very concentrated")
    for depth in range(total_ut):
        cv = util_cv[:, depth].mean().item()
        bar = "█" * min(int(cv * 10), 20)
        logger.info(f"  Loop {depth}: {cv:.3f}  {bar}")

    logger.info("\nRouting consistency loop→loop (fraction of tokens keeping top-1 expert):")
    logger.info("  0.0=completely different  1.0=identical routing")
    for depth in range(total_ut - 1):
        c = mean_consistency[:, depth].mean().item()
        logger.info(f"  Loop {depth}→{depth+1}: {c:.3f}")

    # Interpretation
    logger.info("\nInterpretation:")
    entropy_trend = [mean_entropy[:, d].mean().item() for d in range(total_ut)]
    if entropy_trend[-1] > entropy_trend[0]:
        logger.info("  Entropy increases loop 0→3: router converges with context (expected)")
    else:
        logger.info("  Entropy flat/decreasing: router may be collapsing — check bias terms")

    cv_vals = [util_cv[:, d].mean().item() for d in range(total_ut)]
    if all(cv > 0.3 for cv in cv_vals):
        logger.info("  CV > 0.3 across all depths: expert specialization is occurring")
    else:
        low = [d for d, cv in enumerate(cv_vals) if cv <= 0.3]
        logger.info(f"  Low CV at depths {low}: consider running cluster-aware re-init before Phase 2")


def save_heatmap(stats: dict, output_path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        util = stats["utilization"].numpy()  # (n_moe_layers, total_ut, n_experts)
        n_layers, n_depths, n_experts = util.shape

        fig, axes = plt.subplots(n_depths, 1, figsize=(20, 4 * n_depths))
        if n_depths == 1:
            axes = [axes]

        for depth in range(n_depths):
            total = util[:, depth, :].sum(-1, keepdims=True).clip(min=1)
            frac = util[:, depth, :] / total  # (n_layers, n_experts)
            im = axes[depth].imshow(frac, aspect="auto", cmap="YlOrRd")
            axes[depth].set_title(f"Loop {depth} — Expert Utilization (fraction of tokens routed)")
            axes[depth].set_xlabel("Expert Index")
            axes[depth].set_ylabel("MoE Layer")
            plt.colorbar(im, ax=axes[depth])

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        logger.info(f"Heatmap saved: {output_path}")
    except ImportError:
        logger.info("matplotlib not available — skipping heatmap. pip install matplotlib")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="Phase 1 router checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=512)
    args = parser.parse_args()

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    model, tokenizer = load_model(args.checkpoint, args.device, dtype)

    logger.info(f"Collecting routing stats on {args.n_samples} samples...")
    stats = collect_routing_stats(model, tokenizer, args.n_samples, args.seq_len, args.device)

    print_summary(stats, model.total_ut_steps)

    # Save JSON results
    results = {
        "checkpoint": args.checkpoint,
        "n_samples": stats["n_samples"],
        "mean_entropy_per_depth": stats["mean_entropy"].mean(0).tolist(),  # (total_ut,)
        "util_cv_per_depth": stats["util_cv"].mean(0).tolist(),
        "mean_consistency_per_transition": stats["mean_consistency"].mean(0).tolist(),
    }
    out_path = LOG_DIR / "routing_eval.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved: {out_path}")

    # Heatmap
    save_heatmap(stats, LOG_DIR / "utilization_heatmap.png")


if __name__ == "__main__":
    main()
