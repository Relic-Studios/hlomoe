"""
Phase 3 training: SFT instruction tuning to restore / maintain chat behavior.

What trains:
  - Phase 2 LoRA adapters on expert gate_proj + down_proj (kept trainable)
  - RMoE GRU routers (kept trainable, continue from Phase 2 checkpoint)
  - lm_head (unfrozen — helps chat token distribution align with instruction data)

What's frozen:
  - All Ouro attention, norms, embeddings
  - Expert base weights (gate_proj, up_proj, down_proj originals)
  - NO new LoRA on attention layers

Loss:
  Standard cross-entropy, but ONLY on assistant turns.
  User + system tokens get label=-100 (masked out).

Datasets (interleaved by mix ratio):
  - 40% teknium/OpenHermes-2.5      (messages field)
  - 30% HuggingFaceH4/ultrachat_200k (train_sft split, messages field)
  - 20% meta-math/MetaMathQA         (query / response → formatted as chat)
  - 10% m-a-p/CodeFeedback-Filtered-Instruction  (instruction / output)

Token budget: ~500M tokens at seq=2048, effective bs=512
  → ~6000 steps with grad_accum=8, per-device batch=8, 8 GPUs
  → or ~48000 steps with grad_accum=8, per-device batch=1, 1 GPU

Usage (single GPU):
  python scripts/train_phase3.py \\
    --phase2-checkpoint checkpoints/phase2_final_step32000.pt \\
    --steps 6000 --batch-size 1 --grad-accum-steps 8

Usage (torchrun 8-GPU):
  torchrun --nproc_per_node=8 scripts/train_phase3.py \\
    --phase2-checkpoint checkpoints/phase2_final_step32000.pt \\
    --steps 6000 --batch-size 8 --grad-accum-steps 8 --grad-checkpoint

Resume from a Phase 3 mid-run checkpoint:
  python scripts/train_phase3.py \\
    --phase2-checkpoint checkpoints/phase2_final_step32000.pt \\
    --resume-from-checkpoint checkpoints/phase3_step2000.pt
"""

import sys
import os
import argparse
import json
import logging
import math
import random
import itertools
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import datasets as _ds_preload  # import before transformers — Windows DLL ordering fix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).parent.parent
DIDYMUS_ROOT = ROOT.parent / "didymus"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DIDYMUS_ROOT))

# Checkpoint dir: RunPod volume if available, else local
_RUNPOD_CKPT = Path("/runpod-volume/hlomoe/checkpoints")
CHECKPOINT_DIR = _RUNPOD_CKPT if _RUNPOD_CKPT.exists() else ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Dataset mix ratios (must sum to 1.0)
DATASET_MIX = [
    ("teknium/OpenHermes-2.5",                        "train", 0.40),
    ("HuggingFaceH4/ultrachat_200k",                  "train_sft", 0.30),
    ("meta-math/MetaMathQA",                          "train", 0.20),
    ("m-a-p/CodeFeedback-Filtered-Instruction",       "train", 0.10),
]


# ─── LoRA (copied from Phase 2 so this script is self-contained) ─────────────

class LoRALinear(nn.Module):
    """LoRA wrapper for a frozen Linear layer (identical to train_phase2.py)."""

    def __init__(self, linear: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.frozen = linear
        self.frozen.weight.requires_grad_(False)
        in_features = linear.in_features
        out_features = linear.out_features
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.frozen(x) + self.lora_B(self.lora_A(x)) * self.scale


# ─── Model assembly ──────────────────────────────────────────────────────────

def load_model_for_phase3(args, dtype):
    """
    Load Ouro + OLMoE experts, apply LoRA to experts, load Phase 2 checkpoint,
    then freeze everything except routers, LoRA adapters, and lm_head.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.modeling_hlomoe import HLoMoEModel, HLoMoEDecoderLayer
    from src.router import RMoERouter

    logger.info("Loading Ouro-2.6B...")
    ouro = AutoModelForCausalLM.from_pretrained(
        "ByteDance/Ouro-2.6B",
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="cpu",  # move to device after assembly
    )
    tokenizer = AutoTokenizer.from_pretrained("ByteDance/Ouro-2.6B", trust_remote_code=True)

    experts_path = CHECKPOINT_DIR / "olmoe_experts.pt"
    if not experts_path.exists():
        # Also check local checkpoints dir (non-RunPod)
        local_experts = ROOT / "checkpoints" / "olmoe_experts.pt"
        if local_experts.exists():
            experts_path = local_experts
        else:
            logger.error(f"Expert weights not found at {experts_path}. Run extract_weights.py first.")
            sys.exit(1)

    logger.info("Loading OLMoE experts...")
    experts = torch.load(str(experts_path), map_location="cpu")

    logger.info("Assembling HLoMoE...")
    model = HLoMoEModel.from_pretrained_components(ouro, experts)
    del ouro, experts

    # Apply LoRA adapters (same config as Phase 2)
    lora_rank = args.lora_rank
    lora_alpha = lora_rank * 2
    _apply_lora_to_experts(model, rank=lora_rank, alpha=lora_alpha)

    # Load Phase 2 checkpoint (router + LoRA weights)
    p2_ckpt = args.phase2_checkpoint
    if not os.path.exists(p2_ckpt):
        logger.error(f"Phase 2 checkpoint not found: {p2_ckpt}")
        sys.exit(1)
    logger.info(f"Loading Phase 2 checkpoint: {p2_ckpt}")
    p2_state = torch.load(p2_ckpt, map_location="cpu")["model"]
    missing, unexpected = model.load_state_dict(p2_state, strict=False)
    logger.info(
        f"  Phase 2 weights loaded — missing={len(missing)}, unexpected={len(unexpected)}"
    )

    # Freeze strategy
    _freeze_for_phase3(model)

    model = model.to(args.device)

    if args.grad_checkpoint:
        _enable_gradient_checkpointing(model)
        logger.info("Gradient checkpointing enabled")

    return model, tokenizer


def _apply_lora_to_experts(model, rank: int = 16, alpha: float = 32.0):
    """
    Wrap gate_proj and down_proj of every OLMoE expert with LoRA.
    Also switches expert activations to ReLU² (matching Phase 2).
    Skips experts that already have LoRA wrappers (idempotent).
    """
    from src.modeling_hlomoe import HLoMoEDecoderLayer

    lora_count = 0
    for layer in model.layers:
        if not isinstance(layer, HLoMoEDecoderLayer):
            continue
        moe = layer.mlp
        for expert in list(moe.experts) + [moe.shared_expert]:
            if not isinstance(expert.gate_proj, LoRALinear):
                expert.gate_proj = LoRALinear(expert.gate_proj, rank=rank, alpha=alpha)
                lora_count += 1
            if not isinstance(expert.down_proj, LoRALinear):
                expert.down_proj = LoRALinear(expert.down_proj, rank=rank, alpha=alpha)
                lora_count += 1
            # Ensure ReLU² activation
            expert.act = lambda x: F.relu(x) ** 2
    logger.info(f"LoRA wrappers applied: {lora_count} projections")


def _freeze_for_phase3(model):
    """
    Freeze everything except: RMoE routers, LoRA adapters, lm_head.
    """
    from src.router import RMoERouter

    router_prefixes = {
        name for name, mod in model.named_modules() if isinstance(mod, RMoERouter)
    }

    trainable = frozen = 0
    for name, param in model.named_parameters():
        in_router = any(name == p or name.startswith(p + ".") for p in router_prefixes)
        in_lora = "lora_A" in name or "lora_B" in name
        in_lm_head = name.startswith("lm_head")

        if in_router or in_lora or in_lm_head:
            param.requires_grad_(True)
            trainable += param.numel()
        else:
            param.requires_grad_(False)
            frozen += param.numel()

    logger.info(f"Phase 3 trainable: {trainable / 1e6:.1f}M (router + LoRA + lm_head)")
    logger.info(f"Phase 3 frozen:    {frozen / 1e6:.0f}M")
    return trainable, frozen


def _enable_gradient_checkpointing(model):
    """
    Enable gradient checkpointing on each decoder layer to reduce VRAM.
    Wraps the layer forward with torch.utils.checkpoint.checkpoint.
    """
    import functools
    import types

    for layer in model.layers:
        original_forward = layer.forward

        def make_checkpointed(orig_fwd):
            @functools.wraps(orig_fwd)
            def checkpointed_forward(*args, **kwargs):
                def _fwd(*a, **kw):
                    return orig_fwd(*a, **kw)
                # torch.utils.checkpoint does not support keyword arguments in older
                # PyTorch; pass them positionally where possible via a closure.
                return torch.utils.checkpoint.checkpoint(
                    lambda *a: orig_fwd(*a, **kwargs),
                    *args,
                    use_reentrant=False,
                )
            return checkpointed_forward

        layer.forward = types.MethodType(
            lambda self, *a, _orig=original_forward, **kw: torch.utils.checkpoint.checkpoint(
                lambda *a2: _orig(*a2, **kw), *a, use_reentrant=False
            ),
            layer,
        )


# ─── Dataset ─────────────────────────────────────────────────────────────────

def _messages_from_example(dataset_name: str, example: dict) -> Optional[List[dict]]:
    """
    Extract a list of {"role": ..., "content": ...} messages from a raw example.
    Returns None if the example cannot be parsed.
    """
    if "MetaMathQA" in dataset_name:
        q = example.get("query", "").strip()
        a = example.get("response", "").strip()
        if not q or not a:
            return None
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]

    if "CodeFeedback" in dataset_name:
        q = example.get("instruction", "").strip()
        a = example.get("output", "").strip()
        if not q or not a:
            return None
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]

    # OpenHermes and UltraChat both use a "messages" field
    msgs = example.get("messages", None)
    if msgs is None:
        # Some UltraChat splits use "conversations"
        msgs = example.get("conversations", None)
    if not msgs:
        return None
    # Normalise role names ("human" → "user", "gpt" → "assistant")
    normalised = []
    for m in msgs:
        role = m.get("role", m.get("from", "")).lower()
        content = m.get("content", m.get("value", "")).strip()
        if role in ("human",):
            role = "user"
        elif role in ("gpt", "bot"):
            role = "assistant"
        if role not in ("user", "assistant", "system"):
            continue
        if not content:
            continue
        normalised.append({"role": role, "content": content})
    if len(normalised) < 2:
        return None
    return normalised


def _build_sft_example(
    tokenizer,
    messages: List[dict],
    seq_len: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Tokenise a conversation using the model's chat template.
    Returns (input_ids, labels) tensors of length seq_len, or None if too short.

    Loss masking strategy:
      1. Tokenise the full conversation with apply_chat_template.
      2. Tokenise only the non-assistant portion (everything up to each
         assistant turn) to find where assistant text starts.
      3. Set labels=-100 for all non-assistant tokens.

    This is done by a scan: for each assistant turn we find its start/end
    position in the tokenised sequence and unmask only those ranges.
    """
    # Full sequence
    try:
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        return None

    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(full_ids) < 16:
        return None

    # Truncate / pad to seq_len + 1 (we shift by 1 for LM labels)
    full_ids = full_ids[: seq_len + 1]
    if len(full_ids) < seq_len + 1:
        # Too short — don't pad (we'll skip very short examples)
        if len(full_ids) < 32:
            return None
        # Pad with eos
        pad_id = tokenizer.eos_token_id or 0
        full_ids = full_ids + [pad_id] * (seq_len + 1 - len(full_ids))

    input_ids = torch.tensor(full_ids[:seq_len], dtype=torch.long)
    labels = torch.tensor(full_ids[1: seq_len + 1], dtype=torch.long)

    # ── Loss masking: find assistant turn spans ──────────────────────────────
    # Build assistant-only template boundaries via prefix tokenisation.
    # For each assistant turn we build the "prefix up to this turn" and
    # compare lengths to find where the assistant content starts.
    labels_masked = labels.clone().fill_(-100)

    prefix_msgs: List[dict] = []
    for msg in messages:
        prefix_msgs.append(msg)
        if msg["role"] != "assistant":
            continue

        # Text up through this assistant turn
        try:
            up_to_here = tokenizer.apply_chat_template(
                prefix_msgs,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            continue

        # Text just before this assistant turn (exclude the last message)
        try:
            up_to_before = tokenizer.apply_chat_template(
                prefix_msgs[:-1],
                tokenize=False,
                add_generation_prompt=True,  # adds the "assistant:" prompt
            )
        except Exception:
            continue

        start_ids = tokenizer.encode(up_to_before, add_special_tokens=False)
        end_ids = tokenizer.encode(up_to_here, add_special_tokens=False)

        # Positions in the label tensor (labels[i] = full_ids[i+1])
        # The assistant content occupies full_ids[start:end], so
        # labels[start-1 : end-1] but we need to be careful with off-by-one.
        # Safer: unmask labels positions [start .. end-1] clamped to seq_len.
        start = len(start_ids)
        end = len(end_ids)
        start = max(0, min(start, seq_len))
        end = max(0, min(end, seq_len))
        if end > start:
            labels_masked[start:end] = labels[start:end]

    # If we masked everything (no assistant turns found), skip this example
    if (labels_masked != -100).sum() == 0:
        return None

    return input_ids, labels_masked


def chat_stream(
    tokenizer,
    seq_len: int = 2048,
    seed: int = 42,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Yields (input_ids, labels) pairs from an interleaved mix of SFT datasets.
    Datasets are weighted by DATASET_MIX ratios; examples are drawn by sampling
    a dataset at each step according to those weights.
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    weights = [w for _, _, w in DATASET_MIX]

    # Open streaming iterators for each dataset
    iterators = []
    for name, split, _ in DATASET_MIX:
        try:
            ds = load_dataset(name, split=split, streaming=True, trust_remote_code=True)
            ds = ds.shuffle(seed=seed, buffer_size=5_000)
            iterators.append(iter(ds))
            logger.info(f"Opened dataset: {name} ({split})")
        except Exception as e:
            logger.warning(f"Could not load dataset {name}: {e}. Using empty iterator.")
            iterators.append(iter([]))

    # Cycle through datasets weighted by mix ratios
    dataset_names = [name for name, _, _ in DATASET_MIX]

    while True:
        # Pick dataset proportionally
        idx = rng.choices(range(len(DATASET_MIX)), weights=weights, k=1)[0]
        it = iterators[idx]
        name = dataset_names[idx]

        # Try to get a usable example (skip up to 20 before moving on)
        found = False
        for _ in range(20):
            try:
                example = next(it)
            except StopIteration:
                # Reopen exhausted dataset
                ds_name, split, _ = DATASET_MIX[idx]
                try:
                    ds = load_dataset(ds_name, split=split, streaming=True, trust_remote_code=True)
                    ds = ds.shuffle(seed=seed + 1, buffer_size=5_000)
                    iterators[idx] = iter(ds)
                    it = iterators[idx]
                    example = next(it)
                except Exception:
                    break

            messages = _messages_from_example(name, example)
            if messages is None:
                continue

            result = _build_sft_example(tokenizer, messages, seq_len)
            if result is None:
                continue

            yield result
            found = True
            break

        if not found:
            # All datasets exhausted or errored — just yield a dummy to avoid infinite loop
            # (should never happen in practice with streaming datasets)
            continue


def make_sft_batch(
    stream: Iterator[Tuple[torch.Tensor, torch.Tensor]],
    batch_size: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect batch_size (input_ids, labels) pairs and stack them."""
    input_ids_list = []
    labels_list = []
    for _ in range(batch_size):
        ids, lbls = next(stream)
        input_ids_list.append(ids)
        labels_list.append(lbls)
    input_ids = torch.stack(input_ids_list, dim=0).to(device)
    labels = torch.stack(labels_list, dim=0).to(device)
    return input_ids, labels


# ─── Optimizer ───────────────────────────────────────────────────────────────

def make_optimizer_phase3(
    model,
    lr_router: float = 5e-5,
    lr_lora: float = 2e-5,
    lr_lm_head: float = 2e-5,
):
    """
    Three LR groups: router (highest), LoRA adapters (medium), lm_head (medium).
    """
    from src.router import RMoERouter

    router_prefixes = {
        name for name, mod in model.named_modules() if isinstance(mod, RMoERouter)
    }

    router_params = []
    lora_params = []
    lm_head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        in_router = any(name == p or name.startswith(p + ".") for p in router_prefixes)
        in_lm_head = name.startswith("lm_head")
        in_lora = "lora_A" in name or "lora_B" in name

        if in_router:
            router_params.append(param)
        elif in_lm_head:
            lm_head_params.append(param)
        elif in_lora:
            lora_params.append(param)

    logger.info(
        f"Optimizer groups: router={len(router_params)} tensors, "
        f"lora={len(lora_params)} tensors, "
        f"lm_head={len(lm_head_params)} tensors"
    )

    return AdamW(
        [
            {"params": router_params, "lr": lr_router, "weight_decay": 0.01},
            {"params": lora_params,   "lr": lr_lora,   "weight_decay": 0.01},
            {"params": lm_head_params,"lr": lr_lm_head, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )


# ─── DDP setup ───────────────────────────────────────────────────────────────

def setup_ddp():
    """
    Initialise DDP if running under torchrun. Returns (rank, world_size, is_ddp).
    """
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(rank)
    return rank, world_size, is_ddp


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="HLoMoE Phase 3 SFT Training")
    parser.add_argument(
        "--phase2-checkpoint",
        type=str,
        required=True,
        help="Path to Phase 2 checkpoint (router + LoRA weights)",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Resume a Phase 3 run from this checkpoint (Phase 2 ckpt still required for model init)",
    )
    parser.add_argument("--steps", type=int, default=6000, help="Total optimizer steps")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lr-router", type=float, default=5e-5)
    parser.add_argument("--lr-lora", type=float, default=2e-5)
    parser.add_argument("--lr-lm-head", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-checkpoint", action="store_true", help="Gradient checkpointing")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    args = parser.parse_args()

    rank, world_size, is_ddp = setup_ddp()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        args.dtype
    ]

    # Under DDP, each rank uses its own GPU
    if is_ddp:
        args.device = f"cuda:{rank}"

    if is_main:
        logger.info("=" * 60)
        logger.info("HLoMoE Phase 3 SFT Training")
        logger.info(f"  device: {args.device}  dtype: {args.dtype}")
        logger.info(f"  steps: {args.steps}  batch_size: {args.batch_size}")
        logger.info(f"  grad_accum: {args.grad_accum_steps}  seq_len: {args.seq_len}")
        logger.info(f"  effective_batch: {args.batch_size * args.grad_accum_steps * world_size}")
        logger.info(
            f"  approx tokens: ~{args.steps * args.batch_size * args.grad_accum_steps * world_size * args.seq_len / 1e6:.0f}M"
        )
        logger.info("=" * 60)

    # ── Wandb ──
    wandb_run = None
    if args.wandb and is_main:
        try:
            import wandb
            wandb_run = wandb.init(
                project="hlomoe-sft",
                config=vars(args),
                resume="allow",
            )
            logger.info("Wandb initialised")
        except ImportError:
            logger.warning("wandb not installed — skipping. pip install wandb")

    # ── Model ──
    model, tokenizer = load_model_for_phase3(args, dtype)

    # ── DDP wrap ──
    if is_ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[rank], find_unused_parameters=True)
        raw_model = model.module
    else:
        raw_model = model

    # ── Optimizer + scheduler ──
    optimizer = make_optimizer_phase3(
        raw_model,
        lr_router=args.lr_router,
        lr_lora=args.lr_lora,
        lr_lm_head=args.lr_lm_head,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr_lora * 0.1)

    start_step = 0
    if args.resume_from_checkpoint:
        if not os.path.exists(args.resume_from_checkpoint):
            logger.error(f"Phase 3 resume checkpoint not found: {args.resume_from_checkpoint}")
            sys.exit(1)
        ckpt = torch.load(args.resume_from_checkpoint, map_location=args.device)
        raw_model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = ckpt["step"]
        if is_main:
            logger.info(f"Resumed Phase 3 from step {start_step}")

    # ── Dataset ──
    if is_main:
        logger.info("Opening SFT dataset streams...")
    stream = chat_stream(tokenizer, seq_len=args.seq_len, seed=args.seed + rank)

    # ── Training loop ──
    model.train()
    log_data = []
    accum_loss = 0.0
    accum_assistant_tokens = 0

    for step in range(start_step, args.steps):

        # Warmup LR
        if step < args.warmup_steps:
            lr_scale = (step + 1) / args.warmup_steps
            for pg in optimizer.param_groups:
                pg["lr"] = pg["lr"] * lr_scale  # will be reset by scheduler after warmup

        optimizer.zero_grad()
        step_loss = 0.0
        step_assistant_tokens = 0

        for accum_step in range(args.grad_accum_steps):
            try:
                input_ids, labels = make_sft_batch(stream, args.batch_size, args.device)
            except StopIteration:
                logger.warning("Stream unexpectedly exhausted — reopening")
                stream = chat_stream(tokenizer, seq_len=args.seq_len, seed=args.seed + rank)
                input_ids, labels = make_sft_batch(stream, args.batch_size, args.device)

            out = model(input_ids=input_ids)
            logits = out["logits"]
            B, S, V = logits.shape

            # Only compute loss on assistant tokens (labels != -100)
            loss = F.cross_entropy(
                logits.view(B * S, V),
                labels.view(B * S),
                ignore_index=-100,
            )

            # Scale loss for gradient accumulation
            scaled_loss = loss / args.grad_accum_steps
            scaled_loss.backward()

            n_assistant = (labels != -100).sum().item()
            step_loss += loss.item() * n_assistant
            step_assistant_tokens += n_assistant

        # Gradient clipping
        trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)

        optimizer.step()
        if step >= args.warmup_steps:
            scheduler.step()

        # Average loss over assistant tokens in this step
        if step_assistant_tokens > 0:
            avg_loss = step_loss / step_assistant_tokens
        else:
            avg_loss = float("nan")

        # ── Logging (rank 0 only) ──
        if is_main and step % args.log_every == 0:
            ppl = math.exp(min(avg_loss, 20)) if not math.isnan(avg_loss) else float("nan")
            entropies = [e.item() for e in out.get("entropy_per_loop", [])]
            entropy_str = " | ".join(f"{e:.3f}" for e in entropies) if entropies else "N/A"
            lr_now = optimizer.param_groups[0]["lr"]

            log_entry = {
                "step": step,
                "loss": round(avg_loss, 4),
                "ppl": round(ppl, 2) if not math.isnan(ppl) else None,
                "entropy_per_loop": [round(e, 3) for e in entropies],
                "lr_router": f"{optimizer.param_groups[0]['lr']:.2e}",
                "lr_lora": f"{optimizer.param_groups[1]['lr']:.2e}",
                "lr_lm_head": f"{optimizer.param_groups[2]['lr']:.2e}",
                "assistant_tokens": step_assistant_tokens,
            }
            log_data.append(log_entry)

            logger.info(
                f"step {step:6d}  loss={avg_loss:.4f}  ppl={ppl:.1f}  "
                f"entropy=[{entropy_str}]  lr={lr_now:.2e}  "
                f"ast_toks={step_assistant_tokens}"
            )

            if wandb_run is not None:
                wandb_run.log({
                    "train/loss": avg_loss,
                    "train/ppl": ppl,
                    "train/lr_router": optimizer.param_groups[0]["lr"],
                    "train/lr_lora": optimizer.param_groups[1]["lr"],
                    "train/lr_lm_head": optimizer.param_groups[2]["lr"],
                    "train/assistant_tokens_per_step": step_assistant_tokens,
                }, step=step)

        # ── Checkpoint ──
        if is_main and step > 0 and step % args.save_every == 0:
            ckpt_path = CHECKPOINT_DIR / f"phase3_step{step}.pt"
            # Save: router + LoRA + lm_head state
            save_state = {
                k: v
                for k, v in raw_model.state_dict().items()
                if "router" in k or "lora_A" in k or "lora_B" in k or k.startswith("lm_head")
            }
            torch.save(
                {
                    "step": step,
                    "model": save_state,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "args": vars(args),
                },
                ckpt_path,
            )
            logger.info(f"Checkpoint saved: {ckpt_path}")

            # Flush JSONL log
            log_path = LOG_DIR / "phase3_log.jsonl"
            with open(log_path, "a") as f:
                for entry in log_data:
                    f.write(json.dumps(entry) + "\n")
            log_data = []

    # ── Final save ──
    if is_main:
        final_path = CHECKPOINT_DIR / f"phase3_final_step{args.steps}.pt"
        save_state = {
            k: v
            for k, v in raw_model.state_dict().items()
            if "router" in k or "lora_A" in k or "lora_B" in k or k.startswith("lm_head")
        }
        torch.save(
            {
                "step": args.steps,
                "model": save_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "args": vars(args),
            },
            final_path,
        )
        logger.info(f"Phase 3 complete. Final checkpoint: {final_path}")

        # Flush remaining log
        if log_data:
            log_path = LOG_DIR / "phase3_log.jsonl"
            with open(log_path, "a") as f:
                for entry in log_data:
                    f.write(json.dumps(entry) + "\n")

        if wandb_run is not None:
            wandb_run.finish()

    if is_ddp:
        import torch.distributed as dist
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
