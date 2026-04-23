"""
prepare_corpus.py — Pre-download and tokenize all HLoMoE training datasets.

Downloads raw datasets from HuggingFace, tokenizes with the Ouro tokenizer,
packs into fixed-length chunks (no padding), and saves as Arrow datasets for
fast random-access during training.

Training scripts consume these via:
    from datasets import load_from_disk
    dataset = load_from_disk(f"{data_dir}/phase1_packed")

Phase 1 + 2 (raw LM):
    - HuggingFaceFW/fineweb-edu  (config=sample-10BT, ~8B tokens)
    - open-web-math/open-web-math (split=train, ~7B tokens)
    - Interleaved 70% FineWeb-Edu / 30% OpenWebMath

Phase 3 (instruction fine-tuning):
    - teknium/OpenHermes-2.5
    - HuggingFaceH4/ultrachat_200k  (split=train_sft)
    - meta-math/MetaMathQA
    - m-a-p/CodeFeedback-Filtered-Instruction

Usage:
    python scripts/prepare_corpus.py --phase all
    python scripts/prepare_corpus.py --phase 1
    python scripts/prepare_corpus.py --phase 3 --output-dir /data/hlomoe
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Iterator

import torch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
DIDYMUS_ROOT = ROOT.parent / "didymus"

sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("prepare_corpus")

# ---------------------------------------------------------------------------
# Dataset specs
# ---------------------------------------------------------------------------

# Phase 1/2: raw language modelling
RAW_LM_DATASETS = [
    {
        "name": "fineweb_edu",
        "hf_path": "HuggingFaceFW/fineweb-edu",
        "hf_kwargs": {"name": "sample-10BT", "split": "train"},
        "text_column": "text",
        "weight": 0.70,
        "approx_tokens": 8_000_000_000,
    },
    {
        "name": "open_web_math",
        "hf_path": "open-web-math/open-web-math",
        "hf_kwargs": {"split": "train"},
        "text_column": "text",
        "weight": 0.30,
        "approx_tokens": 7_000_000_000,
    },
]

# Phase 3: instruction tuning
INSTRUCTION_DATASETS = [
    {
        "name": "openhermes_2_5",
        "hf_path": "teknium/OpenHermes-2.5",
        "hf_kwargs": {"split": "train"},
        "format": "chatml",
    },
    {
        "name": "ultrachat_200k",
        "hf_path": "HuggingFaceH4/ultrachat_200k",
        "hf_kwargs": {"split": "train_sft"},
        "format": "messages",
    },
    {
        "name": "metamath_qa",
        "hf_path": "meta-math/MetaMathQA",
        "hf_kwargs": {"split": "train"},
        "format": "query_response",
    },
    {
        "name": "codefeedback",
        "hf_path": "m-a-p/CodeFeedback-Filtered-Instruction",
        "hf_kwargs": {"split": "train"},
        "format": "query_response",
    },
]


# ---------------------------------------------------------------------------
# Tokenizer loading
# ---------------------------------------------------------------------------

def load_tokenizer(hf_token: str | None = None):
    """Load the Ouro-2.6B tokenizer (must match training model)."""
    from transformers import AutoTokenizer

    log.info("Loading tokenizer from ByteDance/Ouro-2.6B ...")
    tok = AutoTokenizer.from_pretrained(
        "ByteDance/Ouro-2.6B",
        token=hf_token,
        use_fast=True,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    log.info("  vocab_size=%d  eos=%r", tok.vocab_size, tok.eos_token)
    return tok


# ---------------------------------------------------------------------------
# Packing helpers
# ---------------------------------------------------------------------------

def token_chunks(
    token_ids: list[int],
    seq_len: int,
) -> Iterator[list[int]]:
    """Yield non-overlapping seq_len windows; drop the trailing partial chunk."""
    for i in range(0, len(token_ids) - seq_len + 1, seq_len):
        yield token_ids[i : i + seq_len]


def pack_dataset(raw_ds, tokenizer, seq_len: int, num_proc: int, text_column: str = "text"):
    """
    Tokenize and pack a raw text dataset into seq_len chunks.

    Returns an in-memory dataset with a single 'input_ids' column of shape [seq_len].
    """
    import datasets as hf_datasets

    log.info("  Tokenizing with %d workers ...", num_proc)

    def tokenize_batch(batch):
        return tokenizer(
            batch[text_column],
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )

    tokenized = raw_ds.map(
        tokenize_batch,
        batched=True,
        num_proc=num_proc,
        remove_columns=raw_ds.column_names,
        desc="Tokenizing",
    )

    log.info("  Packing into seq_len=%d chunks ...", seq_len)

    def pack_batch(batch):
        # Flatten all token sequences in the batch, then re-chunk
        flat: list[int] = []
        for ids in batch["input_ids"]:
            flat.extend(ids)
            flat.append(tokenizer.eos_token_id)  # document boundary

        chunks = list(token_chunks(flat, seq_len))
        return {"input_ids": chunks}

    packed = tokenized.map(
        pack_batch,
        batched=True,
        batch_size=1000,
        num_proc=num_proc,
        remove_columns=["input_ids"],
        desc="Packing",
    )

    # Rename back — map returns a list column, set the format
    # The packed dataset has column "input_ids" with shape [seq_len] per row
    return packed


# ---------------------------------------------------------------------------
# Instruction formatting
# ---------------------------------------------------------------------------

def format_instruction_sample(sample: dict, fmt: str, tokenizer) -> str:
    """Convert an instruction dataset sample to a plain text string."""
    eos = tokenizer.eos_token or "</s>"

    if fmt == "chatml":
        # OpenHermes-2.5: has "conversations" list of {from, value}
        convos = sample.get("conversations", [])
        parts = []
        for turn in convos:
            role = "user" if turn.get("from") == "human" else "assistant"
            parts.append(f"<|im_start|>{role}\n{turn['value']}<|im_end|>\n")
        return "".join(parts) + eos

    elif fmt == "messages":
        # UltraChat: has "messages" list of {role, content}
        messages = sample.get("messages", [])
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        return "".join(parts) + eos

    elif fmt == "query_response":
        # MetaMathQA / CodeFeedback: has "query" and "response" (or "output")
        q = sample.get("query", sample.get("instruction", ""))
        r = sample.get("response", sample.get("output", sample.get("answer", "")))
        return (
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n{r}<|im_end|>\n"
            + eos
        )

    else:
        raise ValueError(f"Unknown instruction format: {fmt!r}")


def pack_instruction_dataset(raw_ds, tokenizer, seq_len: int, num_proc: int, fmt: str):
    """Tokenize and pack an instruction dataset."""
    import datasets as hf_datasets

    log.info("  Formatting as %r + tokenizing with %d workers ...", fmt, num_proc)

    def process_batch(batch):
        texts = [
            format_instruction_sample(
                {k: batch[k][i] for k in batch},
                fmt=fmt,
                tokenizer=tokenizer,
            )
            for i in range(len(next(iter(batch.values()))))
        ]
        encoded = tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        flat: list[int] = []
        for ids in encoded["input_ids"]:
            flat.extend(ids)

        chunks = list(token_chunks(flat, seq_len))
        return {"input_ids": chunks}

    packed = raw_ds.map(
        process_batch,
        batched=True,
        batch_size=500,
        num_proc=num_proc,
        remove_columns=raw_ds.column_names,
        desc=f"Tokenize+pack ({fmt})",
    )
    return packed


# ---------------------------------------------------------------------------
# PT shard output
# ---------------------------------------------------------------------------

def save_as_pt_shards(ds, output_dir: Path, shard_size: int = 25000, prefix: str = "shard"):
    """
    Save a packed HF dataset as .pt tensor shards.

    Each shard is a (shard_size, seq_len) int32 tensor — no PyArrow needed
    to read it. Training scripts load shards one by one with torch.load().

    output_dir/shard_0000.pt, shard_0001.pt, ...
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(ds)
    n_shards = (n + shard_size - 1) // shard_size
    log.info("  Saving %d sequences → %d PT shards of ≤%d (dir: %s)", n, n_shards, shard_size, output_dir)

    for shard_idx in range(n_shards):
        start = shard_idx * shard_size
        end = min(start + shard_size, n)
        shard_ids = ds[start:end]["input_ids"]  # list of lists
        t = torch.tensor(shard_ids, dtype=torch.int32)
        shard_path = output_dir / f"{prefix}_{shard_idx:04d}.pt"
        torch.save(t, shard_path)
        if shard_idx % 10 == 0 or shard_idx == n_shards - 1:
            log.info("  shard %d/%d → %s (%d seqs)", shard_idx + 1, n_shards, shard_path.name, len(t))

    log.info("  Done: %d shards saved to %s", n_shards, output_dir)
    return n_shards


# ---------------------------------------------------------------------------
# Phase preparation
# ---------------------------------------------------------------------------

def prepare_phase_lm(output_dir: Path, tokenizer, seq_len: int, num_proc: int, hf_token: str | None):
    """Download, tokenize, and pack FineWeb-Edu + OpenWebMath interleaved."""
    import datasets as hf_datasets

    out_path = output_dir / "phase1_packed"
    if out_path.exists():
        log.info("phase1_packed already exists at %s — skipping", out_path)
        return

    log.info("=== Preparing Phase 1/2 (raw LM) datasets ===")
    component_paths = []

    for spec in RAW_LM_DATASETS:
        comp_path = output_dir / f"component_{spec['name']}_packed"
        if comp_path.exists():
            log.info("  %s: cached at %s", spec["name"], comp_path)
            component_paths.append((comp_path, spec["weight"], spec["name"]))
            continue

        log.info("  Loading %s ...", spec["hf_path"])
        raw = hf_datasets.load_dataset(
            spec["hf_path"],
            token=hf_token,
            trust_remote_code=True,
            **spec["hf_kwargs"],
        )
        # load_dataset returns DatasetDict if split not specified, Dataset otherwise
        if isinstance(raw, hf_datasets.DatasetDict):
            raw = raw["train"]

        log.info(
            "  %s: %d documents loaded",
            spec["name"],
            len(raw),
        )

        packed = pack_dataset(raw, tokenizer, seq_len, num_proc, spec["text_column"])
        packed.save_to_disk(str(comp_path))
        log.info("  %s: %d chunks saved to %s", spec["name"], len(packed), comp_path)
        component_paths.append((comp_path, spec["weight"], spec["name"]))

    # Interleave at specified weights
    log.info("  Interleaving 70%% FineWeb-Edu / 30%% OpenWebMath ...")
    loaded = []
    weights = []
    for path, w, name in component_paths:
        ds = hf_datasets.load_from_disk(str(path))
        loaded.append(ds)
        weights.append(w)
        log.info("  %s: %d chunks", name, len(ds))

    # Use datasets interleave_datasets for weighted mixing
    interleaved = hf_datasets.interleave_datasets(
        loaded,
        probabilities=weights,
        seed=42,
        stopping_strategy="all_exhausted",
    )

    interleaved.save_to_disk(str(out_path))
    total_tokens = len(interleaved) * seq_len
    log.info(
        "  Phase 1/2 packed: %d chunks = %.2fB tokens saved to %s",
        len(interleaved),
        total_tokens / 1e9,
        out_path,
    )


def prepare_phase_instruction(output_dir: Path, tokenizer, seq_len: int, num_proc: int, hf_token: str | None):
    """Download, tokenize, and pack all Phase 3 instruction datasets."""
    import datasets as hf_datasets

    out_path = output_dir / "phase3_packed"
    if out_path.exists():
        log.info("phase3_packed already exists at %s — skipping", out_path)
        return

    log.info("=== Preparing Phase 3 (instruction) datasets ===")
    component_datasets = []

    for spec in INSTRUCTION_DATASETS:
        comp_path = output_dir / f"component_{spec['name']}_packed"
        if comp_path.exists():
            log.info("  %s: cached at %s", spec["name"], comp_path)
            ds = hf_datasets.load_from_disk(str(comp_path))
            component_datasets.append(ds)
            continue

        log.info("  Loading %s ...", spec["hf_path"])
        raw = hf_datasets.load_dataset(
            spec["hf_path"],
            token=hf_token,
            trust_remote_code=True,
            **spec["hf_kwargs"],
        )
        if isinstance(raw, hf_datasets.DatasetDict):
            raw = raw["train"]

        log.info("  %s: %d examples", spec["name"], len(raw))

        packed = pack_instruction_dataset(
            raw,
            tokenizer,
            seq_len,
            num_proc,
            fmt=spec["format"],
        )
        packed.save_to_disk(str(comp_path))
        log.info("  %s: %d chunks saved to %s", spec["name"], len(packed), comp_path)
        component_datasets.append(packed)

    log.info("  Concatenating all instruction datasets ...")
    combined = hf_datasets.concatenate_datasets(component_datasets)
    combined = combined.shuffle(seed=42)
    combined.save_to_disk(str(out_path))

    total_tokens = len(combined) * seq_len
    log.info(
        "  Phase 3 packed: %d chunks = %.2fB tokens saved to %s",
        len(combined),
        total_tokens / 1e9,
        out_path,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report(output_dir: Path, seq_len: int):
    """Print a summary of what was prepared."""
    import shutil

    log.info("")
    log.info("=== Corpus Report ===")

    phase_info = {
        "phase1_packed": ("Phase 1/2 (raw LM)", "FineWeb-Edu 70% + OpenWebMath 30%"),
        "phase3_packed": ("Phase 3 (instruction)", "OpenHermes + UltraChat + MetaMath + CodeFeedback"),
    }

    total_bytes = 0
    for subdir, (label, sources) in phase_info.items():
        path = output_dir / subdir
        if not path.exists():
            log.info("  %-20s not found", subdir)
            continue

        try:
            import datasets as hf_datasets
            ds = hf_datasets.load_from_disk(str(path))
            n_chunks = len(ds)
            n_tokens = n_chunks * seq_len
            size_bytes = sum(
                f.stat().st_size for f in path.rglob("*") if f.is_file()
            )
            total_bytes += size_bytes
            size_gb = size_bytes / 1024**3

            # Rough training time estimate: ~1M tokens/sec on A100 for small models
            hours_a100 = n_tokens / 1e6 / 3600
            log.info("  %s", label)
            log.info("    Sources  : %s", sources)
            log.info("    Chunks   : %d", n_chunks)
            log.info("    Tokens   : %.2fB", n_tokens / 1e9)
            log.info("    Disk     : %.2f GB", size_gb)
            log.info("    Est. time: %.1f A100-hours (1M tok/s)", hours_a100)
        except Exception as e:
            log.warning("  %s: could not read stats — %s", subdir, e)

    log.info("  Total disk: %.2f GB", total_bytes / 1024**3)
    log.info("")
    log.info("Load in training scripts with:")
    log.info("  from datasets import load_from_disk")
    log.info("  ds = load_from_disk('%s/phase1_packed')", output_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    # Detect default output dir
    if Path("/runpod-volume/hlomoe").exists():
        default_output = "/runpod-volume/hlomoe/data"
    else:
        default_output = str(ROOT / "data")

    p = argparse.ArgumentParser(
        description="Pre-download and tokenize HLoMoE training corpora.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--output-dir",
        default=default_output,
        help="Directory to save tokenized datasets",
    )
    p.add_argument(
        "--phase",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Which phase to prepare (1 and 2 share the same corpus)",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=2048,
        help="Sequence length for packing (must match training script)",
    )
    p.add_argument(
        "--num-proc",
        type=int,
        default=8,
        help="Parallel workers for tokenization/packing",
    )
    p.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="HuggingFace token for private/gated datasets",
    )
    p.add_argument(
        "--output-pt",
        action="store_true",
        help="Also save corpus as .pt tensor shards (no PyArrow at training time — required on Windows)",
    )
    p.add_argument(
        "--pt-shard-size",
        type=int,
        default=25000,
        help="Sequences per .pt shard (25k ≈ 200 MB at seq_len=2048)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output directory: %s", output_dir)

    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token
        log.info("HF_TOKEN set from --hf-token argument")

    tokenizer = load_tokenizer(args.hf_token)

    t0 = time.monotonic()

    if args.phase in ("1", "2", "all"):
        prepare_phase_lm(output_dir, tokenizer, args.seq_len, args.num_proc, args.hf_token)
        if args.output_pt:
            import datasets as hf_datasets
            ds = hf_datasets.load_from_disk(str(output_dir / "phase1_packed"))
            save_as_pt_shards(
                ds,
                output_dir / "phase1_pt_shards",
                shard_size=args.pt_shard_size,
            )

    if args.phase in ("3", "all"):
        prepare_phase_instruction(output_dir, tokenizer, args.seq_len, args.num_proc, args.hf_token)
        if args.output_pt:
            import datasets as hf_datasets
            ds = hf_datasets.load_from_disk(str(output_dir / "phase3_packed"))
            save_as_pt_shards(
                ds,
                output_dir / "phase3_pt_shards",
                shard_size=args.pt_shard_size,
            )

    elapsed = time.monotonic() - t0
    log.info("Preparation complete in %.1f seconds (%.1f minutes)", elapsed, elapsed / 60)

    if args.output_pt:
        log.info("PT shards written. Use --pt-data-dir in training scripts.")

    report(output_dir, args.seq_len)


if __name__ == "__main__":
    main()
