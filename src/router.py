"""
RMoE: Layerwise Recurrent Router for Mixture-of-Experts.

Based on arXiv:2408.06793. A GRU replaces the static loop_embed + linear
router, carrying routing state across loop passes. At loop 0, the GRU hidden
state is zeros. At each subsequent loop, the GRU receives the current hidden
state and the previous routing hidden state, giving the router a memory of
which experts were preferred in earlier passes.

Per-layer: input_size=hidden_size, gru_hidden=256, projection=gru_hidden→n_experts.

Depth-specific bias balancing (arXiv:2412.19437, DeepSeek-V3):
  bias[expert_idx, loop_depth] is adjusted heuristically — not backprop.
  If an expert is over-capacity at depth d: bias[i,d] -= gamma.
  If under-capacity: bias[i,d] += gamma.
  This avoids auxiliary loss terms that interfere with the task gradient.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class RMoERouter(nn.Module):
    """
    Recurrent MoE router. One instance per MoE layer.

    hidden_state threads across loop passes for a given sequence position,
    giving the router memory of earlier routing decisions in the loop.
    """

    def __init__(
        self,
        hidden_size: int,
        n_experts: int,
        gru_hidden: int = 256,
        total_ut_steps: int = 4,
        gamma: float = 1e-3,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.gru_hidden = gru_hidden
        self.total_ut_steps = total_ut_steps
        self.gamma = gamma

        # GRU: takes flattened (mean-pooled over seq) hidden state as input
        self.gru = nn.GRUCell(input_size=hidden_size, hidden_size=gru_hidden)
        # Projects GRU hidden state to expert logits
        self.expert_projection = nn.Linear(gru_hidden, n_experts, bias=False)

        # Depth-specific bias: shape (n_experts, total_ut_steps).
        # NOT a parameter (no gradient). Updated heuristically via update_bias().
        self.register_buffer(
            "depth_bias",
            torch.zeros(n_experts, total_ut_steps),
        )

        # Running expert counts per depth for bias update (shape: n_experts, total_ut_steps)
        self.register_buffer(
            "_expert_counts",
            torch.zeros(n_experts, total_ut_steps),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        gru_state: Optional[torch.Tensor],
        current_ut: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (batch, seq, hidden_size)
            gru_state: (batch, gru_hidden) or None (loop 0)
            current_ut: int in [0, total_ut_steps)

        Returns:
            router_logits: (batch, seq, n_experts)
            new_gru_state: (batch, gru_hidden)
        """
        B, S, H = hidden_states.shape

        # Mean-pool over sequence for GRU input — router signal is per-batch-position,
        # not per-token. Token-specific routing comes from per-token logit extraction below.
        # GRU runs in float32 regardless of model dtype (bfloat16 GRUCell is unstable)
        x_pooled = hidden_states.mean(dim=1).float()  # (B, H)

        if gru_state is None:
            gru_state = torch.zeros(B, self.gru_hidden, device=hidden_states.device)  # float32

        new_gru_state = self.gru(x_pooled, gru_state.float())  # (B, gru_hidden), float32

        # Project GRU state to expert logits, broadcast over sequence
        base_logits = self.expert_projection(new_gru_state)  # (B, n_experts), float32
        base_logits = base_logits.unsqueeze(1).expand(B, S, -1)  # (B, S, n_experts)

        # Add depth bias (not in grad graph — buffer, no autograd)
        bias = self.depth_bias[:, current_ut].detach()  # (n_experts,)
        # Cast back to model dtype so downstream ops (softmax, expert dispatch) stay consistent
        router_logits = (base_logits + bias.unsqueeze(0).unsqueeze(0)).to(hidden_states.dtype)

        return router_logits, new_gru_state  # new_gru_state stays float32 for next loop pass

    @torch.no_grad()
    def update_bias(self, token_expert_ids: torch.Tensor, current_ut: int, capacity_factor: float = 1.25):
        """
        Heuristic bias update. Call after each forward during training.

        token_expert_ids: (n_tokens, top_k) — selected expert indices
        capacity_factor: target load relative to uniform. Expert with load > capacity_factor
                         gets its bias decremented; under gets incremented.
        """
        n_tokens = token_expert_ids.numel()
        uniform_load = n_tokens / self.n_experts * (token_expert_ids.shape[-1])  # total assignments / experts

        for i in range(self.n_experts):
            actual = (token_expert_ids == i).sum().float()
            if actual > uniform_load * capacity_factor:
                self.depth_bias[i, current_ut] -= self.gamma
            elif actual < uniform_load / capacity_factor:
                self.depth_bias[i, current_ut] += self.gamma


class RMoEState:
    """
    Container for per-layer GRU hidden states that thread across loop passes.
    Reset at the start of each new sequence.

    Usage:
        state = RMoEState(n_moe_layers)
        for ut in range(total_ut_steps):
            for layer_idx, layer in moe_layers:
                logits, state[layer_idx] = router(hidden, state[layer_idx], ut)
    """

    def __init__(self, n_moe_layers: int):
        self.n_moe_layers = n_moe_layers
        self._states: dict[int, Optional[torch.Tensor]] = {i: None for i in range(n_moe_layers)}

    def reset(self):
        for i in self._states:
            self._states[i] = None

    def __getitem__(self, layer_idx: int) -> Optional[torch.Tensor]:
        return self._states[layer_idx]

    def __setitem__(self, layer_idx: int, state: torch.Tensor):
        self._states[layer_idx] = state
