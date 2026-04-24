"""
Phase 1 training: RMoE router only, frozen Ouro + OLMoE weights.

What trains: 16 RMoE GRU routers (~30M params total).
What's frozen: all Ouro attention/FFN/norms, all OLMoE expert weights, lm_head.
Loss: standard cross-entropy language modeling.
Dataset: streaming FineWeb-Edu (or any HF text dataset).
Target: 5B tokens (~10K steps at bs=4, seq=2048 on a pod; ~500 steps for local sanity check).

Usage:
  # Local sanity check (100 steps, small batch):
  python scripts/train_phase1.py --steps 100 --batch-size 1 --seq-len 512 --log-every 10

  # Full Phase 1 (pod environment):
  python scripts/train_phase1.py --steps 610000 --batch-size 4 --seq-len 2048

  # Resume from checkpoint:
  python scripts/train_phase1.py --resume checkpoints/phase1_step5000.pt

Environment:
  Activate venv first: .venv/Scripts/activate (Windows) or source .venv/bin/activate (Linux)
  Must have extract_weights.py output: checkpoints/olmoe_experts.pt
"""

import sys
import os
import argparse
import json
import logging
import math
from pathlib import Path
from typing import Optional, Iterator

import datasets as _ds_preload  # import before transformers — Windows DLL ordering fix
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
try:
    from bitsandbytes.optim import AdamW8bit as AdamW
except ImportError:
    pass  # falls back to standard AdamW if bitsandbytes not installed
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).parent.parent
DIDYMUS_ROOT = ROOT.parent / "didymus"
sys.path.insert(0, str(ROOT))           # hlomoe/ — for src.*
sys.path.insert(0, str(DIDYMUS_ROOT))   # C:/Dev/didymus — for research.ouro.*

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_RUNPOD_CKPT = Path("/runpod-volume/hlomoe/checkpoints")
CHECKPOINT_DIR = _RUNPOD_CKPT if _RUNPOD_CKPT.exists() else ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)


# ─── Dataset ────────────────────────────────────────────────────────────────

def token_stream(
    tokenizer,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-10BT",
    seq_len: int = 2048,
    seed: int = 42,
) -> Iterator[torch.Tensor]:
    """
    Yields (seq_len+1,) token tensors from a streaming HF dataset.
    The +1 is for the label shift (input = [:seq_len], labels = [1:seq_len+1]).
    """
    from datasets import load_dataset

    dataset = load_dataset(
        dataset_name,
        name=dataset_config,
        split="train",
        streaming=True,
        trust_remote_code=True,
    ).shuffle(seed=seed, buffer_size=10_000)

    buffer = []
    for example in dataset:
        text = example.get("text", "")
        if not text:
            continue
        tokens = tokenizer.encode(text, add_special_tokens=True)
        buffer.extend(tokens)

        while len(buffer) >= seq_len + 1:
            chunk = torch.tensor(buffer[:seq_len + 1], dtype=torch.long)
            buffer = buffer[seq_len:]  # stride = seq_len (no overlap — efficient)
            yield chunk


def make_batch(stream: Iterator[torch.Tensor], batch_size: int, device: str) -> tuple:
    """Collect batch_size sequences from stream → (input_ids, labels)."""
    seqs = []
    for _ in range(batch_size):
        seqs.append(next(stream))
    batch = torch.stack(seqs, dim=0).long().to(device)  # (B, seq_len+1), int64
    return batch[:, :-1], batch[:, 1:]                  # input_ids, labels


# ─── Training Step ───────────────────────────────────────────────────────────

def compute_loss(model, input_ids: torch.Tensor, labels: torch.Tensor) -> tuple:
    """
    Forward pass and loss computation.
    Returns (lm_loss, entropy_per_loop, out_dict).
    """
    out = model(input_ids=input_ids)
    logits = out["logits"]  # (B, S, vocab_size)

    # Standard cross-entropy LM loss
    B, S, V = logits.shape
    lm_loss = F.cross_entropy(
        logits.view(B * S, V),
        labels.view(B * S),
        ignore_index=-100,
    )

    entropy_per_loop = out.get("entropy_per_loop", [])
    return lm_loss, entropy_per_loop, out


# ─── Main ────────────────────────────────────────────────────────────────────

def _enable_gradient_checkpointing(model):
    """Wrap each decoder layer's forward with activation checkpointing."""
    from torch.utils.checkpoint import checkpoint as ckpt_fn
    import functools

    for layer in model.layers:
        orig_fwd = layer.forward

        @functools.wraps(orig_fwd)
        def make_ckpted(fwd):
            def checkpointed_forward(*args, **kwargs):
                def run(*a):
                    return fwd(*a, **kwargs)
                return ckpt_fn(run, *args, use_reentrant=False)
            return checkpointed_forward

        layer.forward = make_ckpted(orig_fwd)


def main():
    # ── DDP setup ──
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=__import__("datetime").timedelta(minutes=30))
    is_main = (local_rank == 0)

    parser = argparse.ArgumentParser(description="HLoMoE Phase 1 Training")
    parser.add_argument("--steps", type=int, default=100, help="Total training steps")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device batch size")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-checkpoint", action="store_true", help="Activation checkpointing (saves memory)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--device", default=f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--dataset-config", default="sample-10BT")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action="store_true", help="torch.compile — try this, skip if it errors")
    parser.add_argument("--flash-attn", action="store_true", help="Flash Attention 2 (pip install flash-attn)")
    parser.add_argument("--data-dir", type=str, default=None, help="Pre-tokenized Arrow dataset dir from prepare_corpus.py")
    parser.add_argument("--pt-data", type=str, default=None, help="Pre-tokenized .pt tensor file (N, seq_len+1) — fastest, no PyArrow")
    parser.add_argument("--pt-data-dir", type=str, default=None, help="Dir of .pt shard files from prepare_corpus.py --output-pt")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument(
        "--random-routing",
        action="store_true",
        help="Tier 2 ablation: replace learned router with uniform random top-k. "
             "Use with identical --seed and data as the learned run to produce the "
             "null-hypothesis baseline. See TIER2_RUNBOOK.md.",
    )
    parser.add_argument(
        "--use-shared-expert",
        action="store_true",
        help="Enable the always-active shared expert residual. Default off because "
             "it is randomly initialized (see RISKS.md #1). Only flip after proper init.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed + local_rank)
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    effective_batch = args.batch_size * args.grad_accum_steps * world_size
    if is_main:
        logger.info("=" * 60)
        logger.info("HLoMoE Phase 1 Training")
        logger.info(f"  GPUs: {world_size}  device: {args.device}  dtype: {args.dtype}")
        logger.info(f"  steps: {args.steps}  per-device bs: {args.batch_size}  grad_accum: {args.grad_accum_steps}")
        logger.info(f"  effective batch: {effective_batch} seqs × {args.seq_len} = {effective_batch * args.seq_len:,} tokens/step")
        logger.info(f"  total tokens: ~{args.steps * effective_batch * args.seq_len / 1e9:.2f}B")
        logger.info(f"  grad_checkpoint: {args.grad_checkpoint}")
        logger.info("=" * 60)

    # ── Wandb ──
    if args.wandb and is_main:
        import wandb
        wandb.init(project="hlomoe-phase1", config=vars(args))

    # ── Dataset — initialize before any GPU allocation ──
    # PyArrow/datasets DLLs segfault on Windows when loaded after CUDA occupies 17+ GB.
    # --pt-data: plain .pt tensor (N, seq_len+1), no PyArrow dependency — use this on Windows.
    # --data-dir: Arrow dataset from prepare_corpus.py — use on Linux/RunPod.
    # Neither: streaming from HuggingFace Hub (slow, same Windows caveat).
    import random as _random
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("ByteDance/Ouro-2.6B", trust_remote_code=True)

    if args.pt_data_dir:
        # Directory of .pt shard files from prepare_corpus.py --output-pt
        # Each shard is (N, seq_len+1) int32. Cycle shards for infinite stream.
        _shard_paths = sorted(Path(args.pt_data_dir).glob("*.pt"))
        if not _shard_paths:
            logger.error(f"No .pt files found in {args.pt_data_dir}")
            sys.exit(1)
        _rng = _random.Random(args.seed + local_rank)
        _rng.shuffle(_shard_paths)
        if is_main:
            logger.info(f"PT shard dataset: {args.pt_data_dir} ({len(_shard_paths)} shards)")
        def _shard_stream():
            shard_order = list(_shard_paths)
            while True:
                _rng.shuffle(shard_order)
                for shard_path in shard_order:
                    corpus = torch.load(shard_path, map_location="cpu", weights_only=True)
                    indices = list(range(corpus.shape[0]))
                    _rng.shuffle(indices)
                    for idx in indices:
                        yield corpus[idx]
        stream = _shard_stream()
    elif args.pt_data:
        # Load entire tokenized corpus as a CPU tensor, slice at runtime — zero PyArrow
        _corpus = torch.load(args.pt_data, map_location="cpu", weights_only=True)  # (N, S+1)
        _N = _corpus.shape[0]
        _rng = _random.Random(args.seed + local_rank)
        _indices = list(range(_N))
        _rng.shuffle(_indices)
        _pos = [0]
        def _pt_stream():
            while True:
                if _pos[0] >= len(_indices):
                    _rng.shuffle(_indices)
                    _pos[0] = 0
                idx = _indices[_pos[0]]
                _pos[0] += 1
                yield _corpus[idx]
        stream = _pt_stream()
        if is_main:
            logger.info(f"PT tensor dataset: {args.pt_data} ({_N:,} sequences)")
    elif args.data_dir:
        from datasets import load_from_disk
        _ds = load_from_disk(args.data_dir)
        _ds.set_format("torch", columns=["input_ids"])
        _rng2 = _random.Random(args.seed + local_rank)
        def _disk_stream():
            indices = list(range(len(_ds)))
            while True:
                _rng2.shuffle(indices)
                for i in indices:
                    yield _ds[i]["input_ids"]
        stream = _disk_stream()
        if is_main:
            logger.info(f"Arrow dataset: {args.data_dir} ({len(_ds):,} sequences)")
    else:
        if is_main:
            logger.info(f"Streaming dataset: {args.dataset} / {args.dataset_config}")
            logger.info("  Windows tip: run prepare_corpus.py --output-pt to get a .pt file, then --pt-data")
        stream = token_stream(tokenizer, args.dataset, args.dataset_config, args.seq_len, args.seed + local_rank)

    # ── Load model ──
    from transformers import AutoModelForCausalLM

    if is_main:
        logger.info("Loading Ouro-2.6B...")
    # Prefer flash_attention_2 if explicitly requested and importable;
    # otherwise use sdpa (PyTorch 2.x built-in, ~same speed, no compile needed)
    if args.flash_attn:
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except ImportError:
            attn_impl = "sdpa"
            if is_main:
                logger.warning("flash-attn not installed, falling back to sdpa (same speed on 4090)")
    else:
        attn_impl = "sdpa"
    ouro_model = AutoModelForCausalLM.from_pretrained(
        "ByteDance/Ouro-2.6B",
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=args.device,
        attn_implementation=attn_impl,
    )
    if is_main:
        logger.info(f"Attention implementation: {attn_impl}")

    experts_path = CHECKPOINT_DIR / "olmoe_experts.pt"
    if not experts_path.exists():
        logger.error(f"Expert weights not found at {experts_path}. Run extract_weights.py first.")
        sys.exit(1)

    if is_main:
        logger.info("Loading OLMoE experts...")
    experts = torch.load(experts_path, map_location=args.device)

    if is_main:
        logger.info("Assembling HLoMoE...")
    from src.modeling_hlomoe import HLoMoEModel
    model = HLoMoEModel.from_pretrained_components(ouro_model, experts)
    model.to(args.device)
    del ouro_model, experts

    # Tier 2 ablation wiring — see TIER2_RUNBOOK.md
    if args.random_routing:
        model.set_random_routing(True)
        if is_main:
            logger.warning(
                "RANDOM ROUTING ENABLED — learned router output is replaced with "
                "uniform random logits. This is the null-hypothesis baseline."
            )
    if args.use_shared_expert:
        model.set_use_shared_expert(True)
        if is_main:
            logger.warning(
                "SHARED EXPERT ENABLED — uses random init unless SVD-projected from "
                "Ouro FFN. See RISKS.md #1 before trusting results."
            )

    # ── Freeze ──
    from src.trainer import freeze_non_router_params, RoutingMetrics
    trainable, frozen = freeze_non_router_params(model)
    if is_main:
        logger.info(f"Trainable: {trainable / 1e6:.1f}M  Frozen: {frozen / 1e6:.0f}M")

    if args.grad_checkpoint:
        _enable_gradient_checkpointing(model)
        if is_main:
            logger.info("Gradient checkpointing enabled")

    if args.compile:
        if is_main:
            logger.info("torch.compile...")
        model = torch.compile(model)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    raw_model = model.module if is_ddp else model

    # ── Optimizer ──
    optimizer = AdamW(
        [p for p in raw_model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=args.device)
        raw_model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = ckpt["step"]
        if is_main:
            logger.info(f"Resumed from step {start_step}")

    # ── Routing metrics ──
    metrics = RoutingMetrics(
        n_moe_layers=raw_model.n_moe_layers,
        n_experts=64,
        total_ut_steps=raw_model.total_ut_steps,
    )

    # ── Training loop ──
    model.train()
    log_data = []

    for step in range(start_step, args.steps):
        # Warmup LR
        if step < args.warmup_steps:
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * (step + 1) / args.warmup_steps

        optimizer.zero_grad()
        accum_loss = 0.0
        accum_entropy = []

        for micro_step in range(args.grad_accum_steps):
            # Disable gradient sync on all but the last micro-step (DDP optimization)
            sync_ctx = model.no_sync() if (is_ddp and micro_step < args.grad_accum_steps - 1) else __import__("contextlib").nullcontext()
            try:
                input_ids, labels = make_batch(stream, args.batch_size, args.device)
            except StopIteration:
                if is_main:
                    logger.warning("Dataset exhausted — resetting stream")
                stream = token_stream(tokenizer, args.dataset, args.dataset_config, args.seq_len, args.seed + local_rank)
                input_ids, labels = make_batch(stream, args.batch_size, args.device)

            with sync_ctx:
                lm_loss, entropy_per_loop, _ = compute_loss(model, input_ids, labels)
                (lm_loss / args.grad_accum_steps).backward()

            accum_loss += lm_loss.item() / args.grad_accum_steps
            if entropy_per_loop:
                accum_entropy = entropy_per_loop  # take last micro-step's entropy

        router_params = [p for p in raw_model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(router_params, args.grad_clip)
        optimizer.step()
        if step >= args.warmup_steps:
            scheduler.step()

        # ── Logging (rank 0 only) ──
        if is_main and step % args.log_every == 0:
            ppl = math.exp(min(accum_loss, 20))
            entropies = [e.item() for e in accum_entropy] if accum_entropy else []
            lr_now = optimizer.param_groups[0]["lr"]

            log_entry = {
                "step": step,
                "loss": round(accum_loss, 4),
                "ppl": round(ppl, 2),
                "entropy_per_loop": [round(e, 3) for e in entropies],
                "lr": f"{lr_now:.2e}",
                "tokens": step * effective_batch * args.seq_len,
            }
            log_data.append(log_entry)

            entropy_str = " | ".join(f"{e:.3f}" for e in entropies) if entropies else "N/A"
            logger.info(
                f"step {step:6d}  loss={accum_loss:.4f}  ppl={ppl:.1f}  "
                f"entropy=[{entropy_str}]  lr={lr_now:.2e}"
            )

            if args.wandb:
                import wandb
                wandb.log({"loss": accum_loss, "ppl": ppl, "lr": lr_now, "step": step,
                           "tokens": log_entry["tokens"]})

            if step > 0 and (step // args.log_every) % 10 == 0:
                logger.info(metrics.summary())
                metrics.reset()

        # ── Checkpoint (rank 0 only) ──
        if is_main and step > 0 and step % args.save_every == 0:
            ckpt_path = CHECKPOINT_DIR / f"phase1_step{step}.pt"
            torch.save({
                "step": step,
                "model": {k: v for k, v in raw_model.state_dict().items() if "router" in k or "gru" in k},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "args": vars(args),
            }, ckpt_path)
            logger.info(f"Checkpoint saved: {ckpt_path}")

            log_path = LOG_DIR / "phase1_log.jsonl"
            with open(log_path, "a") as f:
                for entry in log_data:
                    f.write(json.dumps(entry) + "\n")
            log_data = []

    # ── Final save (rank 0 only) ──
    if is_main:
        final_path = CHECKPOINT_DIR / f"phase1_final_step{args.steps}.pt"
        torch.save({
            "step": args.steps,
            "model": {k: v for k, v in raw_model.state_dict().items() if "router" in k or "gru" in k},
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "args": vars(args),
        }, final_path)
        logger.info(f"Training complete. Final checkpoint: {final_path}")
        logger.info(metrics.summary())

        if log_data:
            log_path = LOG_DIR / "phase1_log.jsonl"
            with open(log_path, "a") as f:
                for entry in log_data:
                    f.write(json.dumps(entry) + "\n")

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
