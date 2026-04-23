"""
Phase 1 training utilities for HLoMoE.

Freezing strategy:
  - Freeze: all Ouro attention, dense FFN, norms, embeddings, lm_head
  - Freeze: all OLMoE expert weights (gate_proj, up_proj, down_proj, shared expert)
  - Train: RMoE GRU router weights only (~30M params total)

Gradient isolation:
  Setting requires_grad=False on all non-router params is sufficient.
  PyTorch won't compute gradients for frozen tensors, but the routing weights
  (which ARE in the grad graph) can still flow loss signal back to the GRU.
  The dispatcher picks experts based on routing_weights, so lm_loss → logits
  → hidden_states → dispatch_weights → router_logits → GRU.

Depth-aware load balancing:
  Expert bias terms (depth_bias) are updated heuristically after each forward
  pass — not via backprop. This avoids the gradient conflict that auxiliary
  loss terms introduce when the task gradient and the load balancing gradient
  pull in opposite directions.
"""

import torch
import torch.nn as nn
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def freeze_non_router_params(model: nn.Module) -> tuple[int, int]:
    """
    Freeze everything except RMoERouter parameters.
    Returns (trainable_count, frozen_count).

    Strategy: collect all param_names that belong to an RMoERouter submodule
    via named_modules(), then set requires_grad accordingly.
    """
    from src.router import RMoERouter

    # Collect name prefixes for all RMoERouter submodules
    router_prefixes = set()
    for module_name, module in model.named_modules():
        if isinstance(module, RMoERouter):
            router_prefixes.add(module_name)

    trainable = 0
    frozen = 0

    for param_name, param in model.named_parameters():
        # A param is in a router if any router prefix is a prefix of the param name
        in_router = any(
            param_name == prefix or param_name.startswith(prefix + ".")
            for prefix in router_prefixes
        )

        if in_router:
            param.requires_grad_(True)
            trainable += param.numel()
        else:
            param.requires_grad_(False)
            frozen += param.numel()

    logger.info(f"Trainable: {trainable / 1e6:.1f}M params (router only)")
    logger.info(f"Frozen: {frozen / 1e6:.0f}M params")
    return trainable, frozen


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class RoutingMetrics:
    """
    Accumulated routing statistics across a training run.
    Used to evaluate specialization and trigger bias updates.
    """

    def __init__(self, n_moe_layers: int, n_experts: int, total_ut_steps: int):
        self.n_moe_layers = n_moe_layers
        self.n_experts = n_experts
        self.total_ut_steps = total_ut_steps

        # expert_counts[layer, depth, expert] = total tokens routed there
        self.expert_counts = torch.zeros(n_moe_layers, total_ut_steps, n_experts)
        self.entropy_sum = torch.zeros(n_moe_layers, total_ut_steps)
        self.step_count = torch.zeros(n_moe_layers, total_ut_steps)

    def update(
        self,
        layer_idx: int,
        depth: int,
        topk_ids: torch.Tensor,     # (n_tokens, top_k)
        entropy: float,
    ):
        for expert_idx in range(self.n_experts):
            self.expert_counts[layer_idx, depth, expert_idx] += (topk_ids == expert_idx).sum().item()
        self.entropy_sum[layer_idx, depth] += entropy
        self.step_count[layer_idx, depth] += 1

    def mean_entropy(self) -> torch.Tensor:
        safe = self.step_count.clamp(min=1)
        return self.entropy_sum / safe  # (n_moe_layers, total_ut_steps)

    def utilization_cv(self) -> torch.Tensor:
        """Coefficient of variation per (layer, depth). Low = collapsed routing."""
        total = self.expert_counts.sum(-1, keepdim=True).clamp(min=1)
        frac = self.expert_counts / total  # (layers, depths, experts)
        mean = frac.mean(-1, keepdim=True)
        std = frac.std(-1)
        cv = std / mean.squeeze(-1).clamp(min=1e-8)
        return cv  # (n_moe_layers, total_ut_steps)

    def reset(self):
        self.expert_counts.zero_()
        self.entropy_sum.zero_()
        self.step_count.zero_()

    def summary(self) -> str:
        entropy = self.mean_entropy()
        cv = self.utilization_cv()
        lines = ["Routing summary (mean entropy | utilization CV):"]
        for depth in range(self.total_ut_steps):
            e = entropy[:, depth].mean().item()
            c = cv[:, depth].mean().item()
            lines.append(f"  loop {depth}: entropy={e:.3f}  CV={c:.3f}")
        return "\n".join(lines)
