"""
tokenize_corpus.py — Simple corpus tokenizer, Windows-safe.

Streams text from HuggingFace, tokenizes inline (no multiprocessing, no Arrow),
packs into 2049-token chunks, saves as .pt shard files.

Works on Windows where datasets.map(num_proc>1) + CUDA DLLs causes segfaults.

Usage:
    # Phase 1 corpus (FineWeb-Edu — enough for 5B tokens)
    python scripts/tokenize_corpus.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT --shards 100

    # Sanity check (only 10 shards, ~250M tokens)
    python scripts/tokenize_corpus.py --shards 10

    # Then train with:
    # python scripts/train_phase1.py --pt-data-dir data/phase1_pt_shards ...
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import datasets as _datasets_preload  # must be imported before transformers on Windows
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("tokenize_corpus")

SEQ_LEN = 2049          # seq_len + 1 for label shift
SHARD_SIZE = 25_000     # sequences per .pt file (~200 MB each)


def token_stream(tokenizer, dataset_name, dataset_config, text_col="text"):
    """Stream raw token IDs from an HF dataset without downloading everything."""
    from datasets import load_dataset
    ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True)
    for row in ds:
        text = row.get(text_col, row.get("content", ""))
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        yield from ids
        yield tokenizer.eos_token_id  # document boundary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--config", default="sample-10BT")
    p.add_argument("--text-col", default="text")
    p.add_argument("--output-dir", default="data/phase1_pt_shards")
    p.add_argument("--shards", type=int, default=100, help="Number of shards to create (early-stop)")
    p.add_argument("--shard-size", type=int, default=SHARD_SIZE, help="Sequences per shard")
    p.add_argument("--seq-len-plus-one", type=int, default=SEQ_LEN, help="Tokens per sequence (default 2049 for seq_len=2048)")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("ByteDance/Ouro-2.6B", trust_remote_code=True)
    log.info(f"Tokenizer ready. vocab={tokenizer.vocab_size}")

    log.info(f"Streaming {args.dataset} / {args.config} ...")
    log.info(f"  → {args.shards} shards × {args.shard_size} seqs = {args.shards * args.shard_size:,} sequences")
    log.info(f"  → {args.shards * args.shard_size * (args.seq_len_plus_one - 1) / 1e9:.2f}B tokens")
    log.info(f"  → Output: {out_dir}")

    stream = token_stream(tokenizer, args.dataset, args.config, args.text_col)
    buf = []
    shard_idx = 0
    shard_seqs = []

    for tok in stream:
        buf.append(tok)
        if len(buf) >= args.seq_len_plus_one:
            shard_seqs.append(buf[:args.seq_len_plus_one])
            buf = buf[args.seq_len_plus_one:]

            if len(shard_seqs) >= args.shard_size:
                shard_path = out_dir / f"shard_{shard_idx:04d}.pt"
                t = torch.tensor(shard_seqs, dtype=torch.int32)
                torch.save(t, shard_path)
                n_tokens = shard_idx * args.shard_size * (args.seq_len_plus_one - 1)
                log.info(f"  shard {shard_idx:04d} saved → {shard_path.name}  ({n_tokens/1e9:.2f}B tokens total)")
                shard_seqs = []
                shard_idx += 1

                if shard_idx >= args.shards:
                    break

    # Save final partial shard
    if shard_seqs and shard_idx < args.shards:
        shard_path = out_dir / f"shard_{shard_idx:04d}.pt"
        t = torch.tensor(shard_seqs, dtype=torch.int32)
        torch.save(t, shard_path)
        log.info(f"  Final shard {shard_idx:04d} saved → {shard_path.name} ({len(shard_seqs)} seqs)")

    total_tokens = shard_idx * args.shard_size * (args.seq_len_plus_one - 1)
    log.info(f"Done. {shard_idx} shards, ~{total_tokens/1e9:.2f}B tokens → {out_dir}")
    log.info(f"Train with: python scripts/train_phase1.py --pt-data-dir {out_dir} ...")


if __name__ == "__main__":
    main()
