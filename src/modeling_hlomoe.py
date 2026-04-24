"""
HLoMoE: Hybrid Looped Mixture-of-Experts.

Architecture:
  - 48 Ouro layers total (24 physical × 4 loops = 192 effective passes)
  - 16 MoE layers: indices divisible by 3 (0, 3, 6, ..., 45)
  - 32 Dense layers: all others (original Ouro FFN weights)
  - OLMoE experts: 64 experts, top-8 active, hidden=2048, intermediate=1024
  - RMoE GRU router: threads routing state across 4 loop passes

Weight sources:
  - Ouro-2.6B: all attention, norms, embeddings, early_exit_gate, lm_head
  - OLMoE-1B-7B-0924: 64 experts × 16 MoE layers (gate_proj, up_proj, down_proj)
  - RMoE GRU: trained from scratch in Phase 1 (~30M params)

Dimension compatibility:
  - hidden_size: 2048 (both models match exactly)
  - Expert interface: input/output are both 2048-dim
  - intermediate_size: 5632 (Ouro dense) vs 1024 (OLMoE expert) — internal only

This file is standalone: it copies only what's needed from modeling_ouro.py.
To run, Ouro's modeling_ouro.py must be on the Python path (see scripts/verify_forward.py).
"""

from typing import Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F

# Will be set up by verify_forward.py to point at the ouro source directory
# from ouro import OuroAttention, OuroRMSNorm, OuroRotaryEmbedding, OuroConfig
# from ouro import UniversalTransformerCache
from .router import RMoERouter, RMoEState


# Which Ouro layer indices get MoE. Every 3rd = 16 total (maps to OLMoE's 16 layers).
MoE_LAYER_INDICES = set(range(0, 48, 3))  # {0, 3, 6, ..., 45}

# OLMoE expert parameters
OLMOE_N_EXPERTS = 64
OLMOE_TOP_K = 8
OLMOE_INTERMEDIATE = 1024


def make_layer_mapping() -> dict[int, int]:
    """Map OLMoE layer index [0..15] → Ouro layer index [0,3,6,...,45]."""
    return {olmoe_idx: ouro_idx for olmoe_idx, ouro_idx in enumerate(sorted(MoE_LAYER_INDICES))}


class OLMoEExpertMLP(nn.Module):
    """
    Single expert MLP from OLMoE. SwiGLU structure, intermediate=1024.
    Weights loaded directly from OLMoE checkpoint.

    Phase 2: LoRA rank-16 adapters will wrap gate_proj and down_proj.
    Phase 2: Activation switches from SiLU to ReLU² for 90-95% internal sparsity.
    """

    def __init__(self, hidden_size: int = 2048, intermediate_size: int = OLMOE_INTERMEDIATE):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act = nn.SiLU()  # replaced with ReLU² in Phase 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))

    def use_relu2(self):
        """Switch to ReLU² activation for Phase 2."""
        self.act = lambda x: F.relu(x) ** 2


class HLoMoESparseMoE(nn.Module):
    """
    OLMoE-sourced sparse MoE block with RMoE recurrent router.

    Replaces OuroMLP at MoE layer positions. Expert weights loaded from OLMoE.
    Router (GRU) is the only new component trained from scratch.

    Shared expert: always active, same SwiGLU structure as OLMoE experts,
    initialized from Ouro's original FFN weights (first half of intermediate_size
    projected down to OLMOE_INTERMEDIATE). Stabilizes early training.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        n_experts: int = OLMOE_N_EXPERTS,
        top_k: int = OLMOE_TOP_K,
        intermediate_size: int = OLMOE_INTERMEDIATE,
        total_ut_steps: int = 4,
        moe_layer_idx: int = 0,  # index among MoE layers [0..15], for RMoEState lookup
    ):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.moe_layer_idx = moe_layer_idx

        # 64 OLMoE experts
        self.experts = nn.ModuleList([
            OLMoEExpertMLP(hidden_size, intermediate_size)
            for _ in range(n_experts)
        ])

        # Shared expert — randomly initialized, gated off by default.
        # See RISKS.md §1: real Phase 1 should SVD-project Ouro's dense FFN
        # (intermediate=5632) down to 1024 and copy. Until then, keep it off.
        self.shared_expert = OLMoEExpertMLP(hidden_size, intermediate_size)
        self.use_shared_expert = False  # toggle via HLoMoEModel.set_use_shared_expert

        # Tier 2 ablation: replace learned routing with uniform random.
        # Toggle via HLoMoEModel.set_random_routing — default off.
        self.random_routing = False

        # RMoE recurrent router
        self.router = RMoERouter(
            hidden_size=hidden_size,
            n_experts=n_experts,
            gru_hidden=256,
            total_ut_steps=total_ut_steps,
        )

    def forward(
        self,
        x: torch.Tensor,
        current_ut: int,
        rmoe_state: RMoEState,
        training_bias_update: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, RMoEState]:
        """
        Returns:
            output: (batch, seq, hidden)
            router_entropy: scalar — failure signal (high = uncertain routing)
            rmoe_state: updated with new GRU hidden state for this layer
        """
        B, S, H = x.shape

        # RMoE routing: GRU threads state across loop passes.
        # Tier 2 ablation short-circuits to uniform random logits (no GRU update),
        # producing the null-hypothesis baseline for learned-vs-random comparison.
        gru_state = rmoe_state[self.moe_layer_idx]
        if self.random_routing:
            router_logits = torch.randn(
                B, S, self.n_experts, device=x.device, dtype=x.dtype
            )
            new_gru_state = gru_state
        else:
            router_logits, new_gru_state = self.router(x, gru_state, current_ut)
        rmoe_state[self.moe_layer_idx] = new_gru_state  # update in-place

        routing_weights = F.softmax(router_logits, dim=-1)  # (B, S, n_experts)
        topk_weights, topk_ids = torch.topk(routing_weights, self.top_k, dim=-1)  # (B, S, top_k)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # Failure signal: mean router entropy across batch and sequence
        router_entropy = -(routing_weights * (routing_weights + 1e-9).log()).sum(-1).mean()

        # Heuristic bias update during training (not during eval)
        if training_bias_update and self.training:
            self.router.update_bias(topk_ids.view(B * S, self.top_k), current_ut)

        # Sparse expert dispatch — token-sorted for GPU efficiency
        # Sort tokens by their first expert choice so we batch by expert,
        # avoiding 64 separate Python loop iterations per layer.
        x_flat = x.view(B * S, H)
        topk_ids_flat = topk_ids.view(B * S, self.top_k)    # (T, top_k)
        topk_weights_flat = topk_weights.view(B * S, self.top_k)  # (T, top_k)
        T = B * S

        output = torch.zeros_like(x_flat)

        # Only iterate over experts that actually receive tokens (typically ~30-40 of 64)
        active_experts = topk_ids_flat.unique()
        for expert_idx in active_experts.tolist():
            mask = (topk_ids_flat == expert_idx)        # (T, top_k)
            token_mask = mask.any(dim=-1)               # (T,)
            tokens = x_flat[token_mask]                 # (n_routed, H)

            expert_out = self.experts[expert_idx](tokens)  # (n_routed, H)

            # Each routed token may appear multiple times in topk — accumulate weighted
            w = (topk_weights_flat[token_mask] * mask[token_mask].float()).sum(dim=-1, keepdim=True)
            output[token_mask] += expert_out * w

        # Shared expert: gated; default off until properly initialized.
        if self.use_shared_expert:
            shared_out = self.shared_expert(x_flat)
            output = output + shared_out

        return output.view(B, S, H), router_entropy, rmoe_state


class HLoMoEDecoderLayer(nn.Module):
    """
    Hybrid decoder layer. MoE variant — wraps OuroAttention + HLoMoESparseMoE.
    Used for layer indices in MoE_LAYER_INDICES.
    """

    def __init__(self, ouro_layer: nn.Module, moe_block: HLoMoESparseMoE):
        super().__init__()
        # Borrow norms and attention from a standard Ouro decoder layer
        self.self_attn = ouro_layer.self_attn
        self.input_layernorm = ouro_layer.input_layernorm
        self.input_layernorm_2 = ouro_layer.input_layernorm_2
        self.post_attention_layernorm = ouro_layer.post_attention_layernorm
        self.post_attention_layernorm_2 = ouro_layer.post_attention_layernorm_2
        self.attention_type = ouro_layer.attention_type
        self.mlp = moe_block

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        current_ut: int = 0,
        rmoe_state: Optional[RMoEState] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor, RMoEState]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            current_ut=current_ut,
            **kwargs,
        )
        hidden_states = self.input_layernorm_2(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, router_entropy, rmoe_state = self.mlp(
            hidden_states, current_ut=current_ut, rmoe_state=rmoe_state
        )
        hidden_states = self.post_attention_layernorm_2(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, router_entropy, rmoe_state


class HLoMoEModel(nn.Module):
    """
    Full hybrid looped MoE model.

    Wraps a loaded Ouro-2.6B model, replacing 16 of 48 dense layers
    with HLoMoESparseMoE blocks loaded from OLMoE-1B-7B-0924.

    Usage:
        ouro_model = load_ouro("ByteDance/Ouro-2.6B")
        olmoe_experts = load_olmoe_experts("allenai/OLMoE-1B-7B-0924")
        model = HLoMoEModel.from_pretrained_components(ouro_model, olmoe_experts)
    """

    def __init__(self, ouro_model, n_moe_layers: int = 16):
        super().__init__()
        self.config = ouro_model.model.config
        self.embed_tokens = ouro_model.model.embed_tokens
        self.norm = ouro_model.model.norm
        self.rotary_emb = ouro_model.model.rotary_emb
        self.early_exit_gate = ouro_model.model.early_exit_gate
        self.lm_head = ouro_model.lm_head
        self.total_ut_steps = ouro_model.model.total_ut_steps

        self.n_moe_layers = n_moe_layers
        self.moe_layer_indices = sorted(MoE_LAYER_INDICES)

        # Capture UniversalTransformerCache class so forward() doesn't need path hacks
        from research.ouro.modeling_ouro import UniversalTransformerCache
        self._utc_class = UniversalTransformerCache

        # Layers: mix of HLoMoEDecoderLayer (MoE) and original OuroDecoderLayer (dense)
        self.layers = ouro_model.model.layers  # will be patched in from_pretrained_components

    def set_random_routing(self, flag: bool) -> None:
        """Tier 2 ablation: flip every MoE block's router to uniform random."""
        for layer in self.layers:
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, HLoMoESparseMoE):
                mlp.random_routing = flag

    def set_use_shared_expert(self, flag: bool) -> None:
        """Re-enable shared expert residual (after proper init). Default is off."""
        for layer in self.layers:
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, HLoMoESparseMoE):
                mlp.use_shared_expert = flag

    @classmethod
    def from_pretrained_components(
        cls,
        ouro_model,
        olmoe_expert_weights: dict,  # {olmoe_layer_idx: {expert_idx: {gate, up, down}}}
    ) -> "HLoMoEModel":
        """
        Assemble HLoMoE from loaded Ouro + OLMoE expert weights.

        olmoe_expert_weights structure:
          {
            0: {  # OLMoE layer 0 → Ouro layer 0
              0: {"gate_proj": Tensor, "up_proj": Tensor, "down_proj": Tensor},
              ...  # expert 0..63
            },
            ...  # layers 0..15
          }
        """
        model = cls(ouro_model, n_moe_layers=len(olmoe_expert_weights))
        layer_map = make_layer_mapping()  # {olmoe_idx: ouro_idx}

        # Build new layer list, patching MoE layers in
        new_layers = nn.ModuleList()
        moe_layer_counter = 0

        for ouro_idx in range(len(ouro_model.model.layers)):
            if ouro_idx in MoE_LAYER_INDICES:
                olmoe_idx = {v: k for k, v in layer_map.items()}[ouro_idx]
                expert_weight_dict = olmoe_expert_weights[olmoe_idx]

                moe_block = HLoMoESparseMoE(
                    hidden_size=model.config.hidden_size,
                    n_experts=OLMOE_N_EXPERTS,
                    top_k=OLMOE_TOP_K,
                    intermediate_size=OLMOE_INTERMEDIATE,
                    total_ut_steps=model.total_ut_steps,
                    moe_layer_idx=moe_layer_counter,
                )

                # Load OLMoE expert weights
                for expert_idx, weights in expert_weight_dict.items():
                    expert = moe_block.experts[expert_idx]
                    expert.gate_proj.weight.data.copy_(weights["gate_proj"])
                    expert.up_proj.weight.data.copy_(weights["up_proj"])
                    expert.down_proj.weight.data.copy_(weights["down_proj"])

                # Cast expert MLPs to match Ouro dtype (OLMoE checkpoint is float32,
                # Ouro may be bfloat16). Router GRU intentionally stays float32.
                ouro_dtype = next(ouro_model.parameters()).dtype
                for expert in moe_block.experts:
                    expert.to(ouro_dtype)
                moe_block.shared_expert.to(ouro_dtype)

                moe_decoder = HLoMoEDecoderLayer(
                    ouro_layer=ouro_model.model.layers[ouro_idx],
                    moe_block=moe_block,
                )
                new_layers.append(moe_decoder)
                moe_layer_counter += 1
            else:
                # Keep original dense Ouro layer
                new_layers.append(ouro_model.model.layers[ouro_idx])

        model.layers = new_layers
        return model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ):
        from transformers.cache_utils import Cache
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        from transformers.modeling_outputs import CausalLMOutputWithPast

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache is None:
            use_cache = self.config.use_cache

        UniversalTransformerCache = self._utc_class

        if use_cache:
            total_ut = getattr(self.config, "total_ut_steps", 1) or 1
            max_cache_size = self.config.num_hidden_layers * total_ut
            if past_key_values is None or not isinstance(past_key_values, UniversalTransformerCache):
                past_key_values = UniversalTransformerCache(max_cache_size)

        if cache_position is None:
            past_seen = past_key_values.get_seq_length() if past_key_values else 0
            cache_position = torch.arange(
                past_seen, past_seen + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        has_sliding = "sliding_attention" in self.config.layer_types
        mask_kwargs = dict(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
        if has_sliding:
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        hidden_states_list = []
        gate_list = []
        entropy_per_loop = []  # failure signal per loop

        # RMoE state: threads GRU hidden states across loop passes, one per MoE layer
        rmoe_state = RMoEState(self.n_moe_layers)

        for current_ut in range(self.total_ut_steps):
            loop_entropies = []

            for layer in self.layers:
                is_moe = isinstance(layer, HLoMoEDecoderLayer)
                layer_mask = causal_mask_mapping[layer.attention_type]

                if is_moe:
                    hidden_states, router_entropy, rmoe_state = layer(
                        hidden_states,
                        attention_mask=layer_mask,
                        position_ids=position_ids,
                        past_key_value=past_key_values,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        current_ut=current_ut,
                        rmoe_state=rmoe_state,
                        **kwargs,
                    )
                    loop_entropies.append(router_entropy)
                else:
                    # Dense Ouro layer — returns hidden_states tensor directly
                    # (cache is updated in-place via UniversalTransformerCache.update)
                    hidden_states = layer(
                        hidden_states,
                        attention_mask=layer_mask,
                        position_ids=position_ids,
                        past_key_value=past_key_values,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        current_ut=current_ut,
                        **kwargs,
                    )

            hidden_states_normed = self.norm(hidden_states)
            hidden_states_list.append(hidden_states_normed)
            gate_list.append(self.early_exit_gate(hidden_states_normed))
            if loop_entropies:
                entropy_per_loop.append(torch.stack(loop_entropies).mean())

        # Use final loop's hidden states for logits
        logits = self.lm_head(hidden_states_list[-1])

        return {
            "logits": logits,
            "hidden_states_list": hidden_states_list,  # one per loop pass
            "gate_list": gate_list,
            "entropy_per_loop": entropy_per_loop,  # failure signal per loop
            "past_key_values": past_key_values if use_cache else None,
        }
