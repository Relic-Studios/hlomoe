"""
Phase 2 training: LoRA adapters on expert weights + router fine-tuning.

What trains:
  - LoRA rank-16 adapters on gate_proj + down_proj of each OLMoE expert (~100M params)
  - RMoE GRU routers (continue from Phase 1 checkpoint)

What's frozen:
  - Expert base weights (gate_proj, up_proj, down_proj original)
  - All Ouro attention, norms, embeddings

Changes from Phase 1:
  - ReLU² replaces SiLU in expert MLPs (90-95% internal sparsity, prevents loop-depth interference)
  - LoRA wrapped on gate_proj and down_proj only (not up_proj — matches arXiv:2606.16206 best practice)
  - Lower LR for expert LoRA (5e-5) vs router GRU (1e-4)

Token budget: 20B tokens (~32K steps at bs=4, seq=2048)

Usage:
  python scripts/train_phase2.py --phase1-checkpoint checkpoints/phase1_final_step610000.pt
"""

import sys
import os
import argparse
import json
import logging
import math
from pathlib import Path

import datasets as _ds_preload  # import before transformers — Windows DLL ordering fix
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
try:
    from bitsandbytes.optim import AdamW8bit as AdamW
except ImportError:
    pass
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).parent.parent
DIDYMUS_ROOT = ROOT.parent / "didymus"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DIDYMUS_ROOT))

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
_RUNPOD_CKPT = Path("/runpod-volume/hlomoe/checkpoints")
CHECKPOINT_DIR = _RUNPOD_CKPT if _RUNPOD_CKPT.exists() else ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


class LoRALinear(nn.Module):
    """
    LoRA wrapper for a frozen Linear layer.
    output = frozen_weight @ x + lora_B @ lora_A @ x * scale
    where scale = alpha / rank.

    Only lora_A and lora_B are trainable.
    """

    def __init__(self, linear: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.frozen = linear
        self.frozen.weight.requires_grad_(False)

        in_features = linear.in_features
        out_features = linear.out_features
        self.rank = rank
        self.scale = alpha / rank

        # LoRA decomposition: (out, rank) @ (rank, in) — merged during inference
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        # Init: A with kaiming, B with zeros (so LoRA starts at identity perturbation)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.frozen(x) + self.lora_B(self.lora_A(x)) * self.scale

    def merge_weights(self) -> nn.Linear:
        """Merge LoRA into base weights for inference (no overhead at deployment)."""
        merged = nn.Linear(
            self.frozen.in_features,
            self.frozen.out_features,
            bias=self.frozen.bias is not None,
        )
        merged.weight.data = (
            self.frozen.weight.data + (self.lora_B.weight @ self.lora_A.weight) * self.scale
        )
        if self.frozen.bias is not None:
            merged.bias.data = self.frozen.bias.data.clone()
        return merged


def apply_lora_to_experts(model, rank: int = 16, alpha: float = 32.0):
    """
    Wrap gate_proj and down_proj of every OLMoE expert with LoRA.
    Also switches expert activations from SiLU to ReLU².
    """
    from src.modeling_hlomoe import HLoMoEDecoderLayer, OLMoEExpertMLP

    lora_param_count = 0

    for layer in model.layers:
        if not isinstance(layer, HLoMoEDecoderLayer):
            continue

        moe = layer.mlp
        for expert in moe.experts:
            # Wrap gate_proj and down_proj with LoRA
            expert.gate_proj = LoRALinear(expert.gate_proj, rank=rank, alpha=alpha)
            expert.down_proj = LoRALinear(expert.down_proj, rank=rank, alpha=alpha)

            # Switch to ReLU² for 90-95% activation sparsity
            expert.act = lambda x: F.relu(x) ** 2

            # Count LoRA params
            for name in ("gate_proj", "down_proj"):
                wrapper = getattr(expert, name)
                lora_param_count += sum(p.numel() for p in [wrapper.lora_A.weight, wrapper.lora_B.weight])

        # Also LoRA the shared expert (it participates in every forward pass)
        moe.shared_expert.gate_proj = LoRALinear(moe.shared_expert.gate_proj, rank=rank, alpha=alpha)
        moe.shared_expert.down_proj = LoRALinear(moe.shared_expert.down_proj, rank=rank, alpha=alpha)
        moe.shared_expert.act = lambda x: F.relu(x) ** 2

    logger.info(f"LoRA applied: {lora_param_count / 1e6:.1f}M trainable LoRA params")
    return lora_param_count


def freeze_for_phase2(model, phase1_checkpoint: str):
    """
    Freeze everything except RMoE routers and LoRA adapters.
    Load Phase 1 router weights before freezing.
    """
    from src.router import RMoERouter

    # Load Phase 1 router weights
    if phase1_checkpoint and os.path.exists(phase1_checkpoint):
        ckpt = torch.load(phase1_checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=False)
        logger.info(f"Loaded Phase 1 router weights from {phase1_checkpoint}")

    trainable = 0
    frozen = 0

    for name, param in model.named_parameters():
        is_router = any(
            name == prefix or name.startswith(prefix + ".")
            for prefix, mod in model.named_modules()
            if isinstance(mod, RMoERouter)
            for prefix in [prefix]
        )
        is_lora = "lora_A" in name or "lora_B" in name

        if is_router or is_lora:
            param.requires_grad_(True)
            trainable += param.numel()
        else:
            param.requires_grad_(False)
            frozen += param.numel()

    logger.info(f"Phase 2 trainable: {trainable / 1e6:.1f}M (router + LoRA)")
    logger.info(f"Phase 2 frozen: {frozen / 1e6:.0f}M")
    return trainable, frozen


def make_optimizer(model, lr_router: float = 1e-4, lr_lora: float = 5e-5):
    """Separate LR groups for router (higher) and LoRA adapters (lower)."""
    from src.router import RMoERouter

    router_params = []
    lora_params = []

    router_prefixes = {
        name for name, mod in model.named_modules() if isinstance(mod, RMoERouter)
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        in_router = any(name == p or name.startswith(p + ".") for p in router_prefixes)
        if in_router:
            router_params.append(param)
        else:
            lora_params.append(param)

    return AdamW(
        [
            {"params": router_params, "lr": lr_router, "weight_decay": 0.01},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )


def main():
    # ── DDP setup ──
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=__import__("datetime").timedelta(minutes=30))
    is_main = (local_rank == 0)

    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-checkpoint", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Resume from Phase 2 mid-run checkpoint")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device batch size")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lr-router", type=float, default=1e-4)
    parser.add_argument("--lr-lora", type=float, default=5e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--device", default=f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--flash-attn", action="store_true")
    parser.add_argument("--data-dir", type=str, default=None, help="Pre-tokenized dataset from prepare_corpus.py")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    effective_batch = args.batch_size * args.grad_accum_steps * world_size

    if is_main:
        logger.info("=" * 60)
        logger.info("HLoMoE Phase 2 Training (LoRA + Router)")
        logger.info(f"  GPUs: {world_size}  LoRA rank: {args.lora_rank}")
        logger.info(f"  lr_router: {args.lr_router}  lr_lora: {args.lr_lora}")
        logger.info(f"  effective batch: {effective_batch} × {args.seq_len} = {effective_batch * args.seq_len:,} tok/step")
        logger.info(f"  total tokens: ~{args.steps * effective_batch * args.seq_len / 1e9:.2f}B")
        logger.info("=" * 60)

    if args.wandb and is_main:
        import wandb
        wandb.init(project="hlomoe-phase2", config=vars(args))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.modeling_hlomoe import HLoMoEModel
    from scripts.train_phase1 import token_stream, make_batch

    if args.flash_attn:
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except ImportError:
            attn_impl = "sdpa"
            logger.warning("flash-attn not installed, falling back to sdpa")
    else:
        attn_impl = "sdpa"
    ouro = AutoModelForCausalLM.from_pretrained(
        "ByteDance/Ouro-2.6B", trust_remote_code=True, torch_dtype=dtype,
        device_map=args.device, attn_implementation=attn_impl,
    )
    logger.info(f"Attention implementation: {attn_impl}")
    tokenizer = AutoTokenizer.from_pretrained("ByteDance/Ouro-2.6B", trust_remote_code=True)
    experts = torch.load(CHECKPOINT_DIR / "olmoe_experts.pt", map_location=args.device)

    model = HLoMoEModel.from_pretrained_components(ouro, experts)
    model.to(args.device)
    del ouro, experts

    lora_params = apply_lora_to_experts(model, rank=args.lora_rank, alpha=args.lora_rank * 2)
    freeze_for_phase2(model, args.phase1_checkpoint)

    if args.grad_checkpoint:
        from scripts.train_phase1 import _enable_gradient_checkpointing
        _enable_gradient_checkpointing(model)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    raw_model = model.module if is_ddp else model

    optimizer = make_optimizer(raw_model, args.lr_router, args.lr_lora)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr_lora * 0.1)

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=args.device)
        raw_model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = ckpt.get("step", 0)
        if is_main:
            logger.info(f"Resumed from step {start_step}")

    if args.data_dir:
        from datasets import load_from_disk
        _ds = load_from_disk(args.data_dir)
        _ds.set_format("torch", columns=["input_ids"])
        _rng = __import__("random").Random(args.seed + local_rank if hasattr(args, "seed") else local_rank)
        def _disk_stream():
            indices = list(range(len(_ds)))
            while True:
                _rng.shuffle(indices)
                for i in indices:
                    yield _ds[i]["input_ids"]
        stream = _disk_stream()
        if is_main:
            logger.info(f"Fast disk dataset: {args.data_dir} ({len(_ds):,} sequences)")
    else:
        stream = token_stream(tokenizer, seq_len=args.seq_len, seed=args.batch_size + local_rank)
    model.train()
    log_data = []

    for step in range(start_step, args.steps):
        optimizer.zero_grad()
        accum_loss = 0.0

        for micro_step in range(args.grad_accum_steps):
            sync_ctx = model.no_sync() if (is_ddp and micro_step < args.grad_accum_steps - 1) else __import__("contextlib").nullcontext()
            try:
                input_ids, labels = make_batch(stream, args.batch_size, args.device)
            except StopIteration:
                stream = token_stream(tokenizer, seq_len=args.seq_len, seed=step + local_rank)
                input_ids, labels = make_batch(stream, args.batch_size, args.device)

            with sync_ctx:
                out = model(input_ids=input_ids)
                logits = out["logits"]
                B, S, V = logits.shape
                loss = F.cross_entropy(logits.view(B * S, V), labels.view(B * S), ignore_index=-100)
                (loss / args.grad_accum_steps).backward()

            accum_loss += loss.item() / args.grad_accum_steps

        trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()
        scheduler.step()

        if is_main and step % args.log_every == 0:
            ppl = math.exp(min(accum_loss, 20))
            entropies = [e.item() for e in out.get("entropy_per_loop", [])]
            entropy_str = " | ".join(f"{e:.3f}" for e in entropies) if entropies else "N/A"
            lr_router = optimizer.param_groups[0]["lr"]
            lr_lora = optimizer.param_groups[1]["lr"]
            logger.info(
                f"step {step:6d}  loss={accum_loss:.4f}  ppl={ppl:.1f}  "
                f"entropy=[{entropy_str}]  lr_r={lr_router:.2e}  lr_l={lr_lora:.2e}"
            )
            log_data.append({"step": step, "loss": round(accum_loss, 4), "ppl": round(ppl, 2),
                             "tokens": step * effective_batch * args.seq_len})
            if args.wandb:
                import wandb
                wandb.log({"loss": accum_loss, "ppl": ppl, "step": step})

        if is_main and step > 0 and step % args.save_every == 0:
            ckpt_path = CHECKPOINT_DIR / f"phase2_step{step}.pt"
            trainable_state = {k: v for k, v in raw_model.state_dict().items()
                               if "router" in k or "lora_A" in k or "lora_B" in k}
            torch.save({"step": step, "model": trainable_state,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "args": vars(args)}, ckpt_path)
            logger.info(f"Checkpoint saved: {ckpt_path}")
            if log_data:
                with open(LOG_DIR / "phase2_log.jsonl", "a") as f:
                    for entry in log_data:
                        f.write(json.dumps(entry) + "\n")
                log_data = []

    if is_main:
        final_path = CHECKPOINT_DIR / f"phase2_final_step{args.steps}.pt"
        trainable_state = {k: v for k, v in raw_model.state_dict().items()
                           if "router" in k or "lora_A" in k or "lora_B" in k}
        torch.save({"step": args.steps, "model": trainable_state, "args": vars(args)}, final_path)
        logger.info(f"Phase 2 complete: {final_path}")

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
