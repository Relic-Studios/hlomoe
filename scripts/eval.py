"""
HLoMoE evaluation harness — regression suite for any training phase.

Tests:
  1. Turn sequencing   — model generates complete assistant response, correct EOS,
                         no role-confusion markers
  2. Perplexity        — eval-set PPL on 500 FineWeb-Edu examples
  3. GSM8K 5-shot      — 100 random problems, greedy decode, extract final number
  4. Loop utility      — compare 1-loop vs 4-loop on 20 reasoning prompts
  5. Router entropy    — check routing hasn't collapsed (50 examples)

Usage:
  # Full eval after Phase 3:
  python scripts/eval.py --checkpoint checkpoints/phase3_final_step6000.pt --phase 3

  # Quick CI check (skip GSM8K):
  python scripts/eval.py --checkpoint checkpoints/phase3_final_step6000.pt --phase 3 --quick

  # Phase 1 (router-only checkpoint):
  python scripts/eval.py --checkpoint checkpoints/phase1_final_step610000.pt --phase 1

  # CPU eval for debugging:
  python scripts/eval.py --checkpoint ... --phase 3 --device cpu --quick
"""

import sys
import os
import json
import math
import logging
import argparse
import random
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent.parent
DIDYMUS_ROOT = ROOT.parent / "didymus"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DIDYMUS_ROOT))

_RUNPOD_CKPT = Path("/runpod-volume/hlomoe/checkpoints")
CHECKPOINT_DIR = _RUNPOD_CKPT if _RUNPOD_CKPT.exists() else ROOT / "checkpoints"

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── LoRA (self-contained copy so eval.py has no train_phase* dependency) ────

class LoRALinear(torch.nn.Module):
    def __init__(self, linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        import math as _math
        self.frozen = linear
        self.frozen.weight.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = torch.nn.Linear(linear.in_features, rank, bias=False)
        self.lora_B = torch.nn.Linear(rank, linear.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.lora_A.weight, a=_math.sqrt(5))
        torch.nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.frozen(x) + self.lora_B(self.lora_A(x)) * self.scale


# ─── Model loading ───────────────────────────────────────────────────────────

def load_model(checkpoint: Optional[str], phase: int, device: str, dtype):
    """
    Assemble HLoMoE from Ouro + OLMoE experts, apply LoRA if phase >= 2,
    then load checkpoint weights via strict=False.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.modeling_hlomoe import HLoMoEModel, HLoMoEDecoderLayer

    logger.info("Loading Ouro-2.6B...")
    ouro = AutoModelForCausalLM.from_pretrained(
        "ByteDance/Ouro-2.6B",
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="cpu",
    )
    tokenizer = AutoTokenizer.from_pretrained("ByteDance/Ouro-2.6B", trust_remote_code=True)

    experts_path = CHECKPOINT_DIR / "olmoe_experts.pt"
    if not experts_path.exists():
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

    # Phase 2+ needs LoRA wrappers so checkpoint keys match
    if phase >= 2:
        _apply_lora(model, rank=16, alpha=32.0)

    if checkpoint:
        logger.info(f"Loading checkpoint: {checkpoint}")
        ckpt = torch.load(checkpoint, map_location="cpu")
        state = ckpt.get("model", ckpt)  # handle both wrapped and raw state dicts
        missing, unexpected = model.load_state_dict(state, strict=False)
        logger.info(
            f"  Checkpoint loaded — missing={len(missing)}, unexpected={len(unexpected)}"
        )
        if missing:
            logger.debug(f"  Missing keys (first 10): {missing[:10]}")

    model = model.to(device)
    model.eval()
    return model, tokenizer


def _apply_lora(model, rank: int = 16, alpha: float = 32.0):
    from src.modeling_hlomoe import HLoMoEDecoderLayer
    count = 0
    for layer in model.layers:
        if not isinstance(layer, HLoMoEDecoderLayer):
            continue
        moe = layer.mlp
        for expert in list(moe.experts) + [moe.shared_expert]:
            if not isinstance(expert.gate_proj, LoRALinear):
                expert.gate_proj = LoRALinear(expert.gate_proj, rank=rank, alpha=alpha)
                count += 1
            if not isinstance(expert.down_proj, LoRALinear):
                expert.down_proj = LoRALinear(expert.down_proj, rank=rank, alpha=alpha)
                count += 1
            expert.act = lambda x: F.relu(x) ** 2
    logger.info(f"LoRA wrappers applied: {count} projections")


# ─── Generation helper ────────────────────────────────────────────────────────

@torch.no_grad()
def greedy_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    device: str = "cuda",
) -> Tuple[torch.Tensor, str]:
    """
    Greedy decoding. Returns (generated_ids, decoded_text).
    Stops at EOS or max_new_tokens.
    """
    eos_id = tokenizer.eos_token_id
    # Also stop on common end-of-turn tokens
    stop_ids = {eos_id} if eos_id is not None else set()
    # Ouro / ChatML end-of-turn token
    for marker in ["<|im_end|>", "</s>", "<|end_of_text|>"]:
        tid = tokenizer.convert_tokens_to_ids(marker)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id:
            stop_ids.add(tid)

    generated = input_ids.clone().to(device)
    past_key_values = None

    for _ in range(max_new_tokens):
        out = model(input_ids=generated[:, -1:] if past_key_values is not None else generated)
        logits = out["logits"][:, -1, :]  # (1, vocab)
        next_token = logits.argmax(dim=-1, keepdim=True)  # (1, 1)
        generated = torch.cat([generated, next_token], dim=1)
        if next_token.item() in stop_ids:
            break

    new_tokens = generated[0, input_ids.shape[1]:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return new_tokens, decoded


# ─── Test 1: Turn sequencing ─────────────────────────────────────────────────

# A handful of representative prompts — diverse in topic
TURN_SEQ_PROMPTS = [
    "What is the capital of France?",
    "Explain the difference between supervised and unsupervised learning.",
    "Write a Python function that reverses a string.",
    "What causes rainbows to appear in the sky?",
    "Summarise the plot of Romeo and Juliet in two sentences.",
    "How do you calculate compound interest?",
    "What are three benefits of regular exercise?",
    "Translate 'Hello, how are you?' into Spanish.",
    "What is Newton's second law of motion?",
    "Give me a recipe for scrambled eggs.",
]

ROLE_CONFUSION_PATTERNS = [
    re.compile(r"(?i)\bHuman\s*:", re.MULTILINE),
    re.compile(r"(?i)\bUser\s*:", re.MULTILINE),
    re.compile(r"(?i)\bAssistant\s*:", re.MULTILINE),
    re.compile(r"(?i)\[INST\]"),
    re.compile(r"(?i)\[/INST\]"),
]


def test_turn_sequencing(model, tokenizer, device: str) -> dict:
    """
    For each prompt, apply chat template, generate a response, and check:
      - Response is non-empty
      - Response ends with EOS / end-of-turn token (or we hit max_new_tokens)
      - No role-confusion markers in the response
    """
    logger.info("[Test 1] Turn sequencing...")

    eos_tokens = set()
    for marker in ["<|im_end|>", "</s>", "<|end_of_text|>", "<|eot_id|>"]:
        tid = tokenizer.convert_tokens_to_ids(marker)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id:
            eos_tokens.add(tokenizer.decode([tid]))
    if tokenizer.eos_token:
        eos_tokens.add(tokenizer.eos_token)

    results = []
    pass_count = 0

    for prompt in TURN_SEQ_PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        try:
            chat_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception as e:
            logger.warning(f"apply_chat_template failed: {e}")
            chat_text = f"User: {prompt}\nAssistant:"

        input_ids = torch.tensor(
            [tokenizer.encode(chat_text, add_special_tokens=False)], dtype=torch.long
        ).to(device)

        new_ids, response = greedy_generate(
            model, tokenizer, input_ids, max_new_tokens=200, device=device
        )

        # Checks
        non_empty = len(response.strip()) > 0
        # EOS check: did we stop early (before max_new_tokens)?
        stopped_at_eos = len(new_ids) < 200
        # Role confusion
        role_confused = any(p.search(response) for p in ROLE_CONFUSION_PATTERNS)

        passed = non_empty and not role_confused
        pass_count += int(passed)

        results.append({
            "prompt": prompt,
            "response_preview": response[:120].replace("\n", " "),
            "non_empty": non_empty,
            "stopped_at_eos": stopped_at_eos,
            "role_confused": role_confused,
            "passed": passed,
        })

        status = "PASS" if passed else "FAIL"
        logger.info(
            f"  [{status}] '{prompt[:40]}...' → '{response[:60].strip()}'"
            f"  eos={stopped_at_eos}  role_confused={role_confused}"
        )

    overall_pass = pass_count == len(TURN_SEQ_PROMPTS)
    logger.info(
        f"Turn sequencing: {pass_count}/{len(TURN_SEQ_PROMPTS)} passed "
        f"({'PASS' if overall_pass else 'FAIL'})"
    )

    return {
        "test": "turn_sequencing",
        "passed": overall_pass,
        "pass_count": pass_count,
        "total": len(TURN_SEQ_PROMPTS),
        "details": results,
    }


# ─── Test 2: Perplexity ───────────────────────────────────────────────────────

@torch.no_grad()
def test_perplexity(model, tokenizer, device: str, n_samples: int = 500, seq_len: int = 512) -> dict:
    """
    Compute eval-set perplexity on FineWeb-Edu examples (skipped past training split).
    """
    logger.info(f"[Test 2] Perplexity on {n_samples} FineWeb-Edu samples (seq_len={seq_len})...")
    from datasets import load_dataset

    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
        trust_remote_code=True,
    ).skip(200_000)  # skip training data

    total_loss = 0.0
    total_tokens = 0
    sample_count = 0

    for example in dataset:
        if sample_count >= n_samples:
            break
        text = example.get("text", "")
        if not text:
            continue

        tokens = tokenizer.encode(text, add_special_tokens=True)[: seq_len + 1]
        if len(tokens) < 16:
            continue

        # Pad to seq_len+1 if needed
        if len(tokens) < seq_len + 1:
            pad_id = tokenizer.eos_token_id or 0
            tokens = tokens + [pad_id] * (seq_len + 1 - len(tokens))

        input_ids = torch.tensor([tokens[:seq_len]], dtype=torch.long).to(device)
        labels = torch.tensor([tokens[1: seq_len + 1]], dtype=torch.long).to(device)

        out = model(input_ids=input_ids)
        logits = out["logits"]
        B, S, V = logits.shape

        loss = F.cross_entropy(
            logits.view(B * S, V),
            labels.view(B * S),
            ignore_index=-100,
            reduction="sum",
        )
        n_tokens = (labels != -100).sum().item()
        total_loss += loss.item()
        total_tokens += n_tokens
        sample_count += 1

        if sample_count % 100 == 0:
            running_ppl = math.exp(min(total_loss / max(total_tokens, 1), 20))
            logger.info(f"  {sample_count}/{n_samples}  running_ppl={running_ppl:.2f}")

    ppl = math.exp(min(total_loss / max(total_tokens, 1), 20))
    logger.info(f"Perplexity: {ppl:.3f}  (tokens={total_tokens})")

    return {
        "test": "perplexity",
        "ppl": round(ppl, 3),
        "n_samples": sample_count,
        "total_tokens": total_tokens,
    }


# ─── Test 3: GSM8K 5-shot ─────────────────────────────────────────────────────

# Fixed 5-shot examples (same across all evaluations for reproducibility)
GSM8K_FEW_SHOT = [
    {
        "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
        "answer": "72",
    },
    {
        "question": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
        "answer": "10",
    },
    {
        "question": "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
        "answer": "5",
    },
    {
        "question": "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read tomorrow?",
        "answer": "42",
    },
    {
        "question": "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?",
        "answer": "624",
    },
]


def _format_gsm8k_prompt(tokenizer, few_shot: list, question: str) -> str:
    """Format 5-shot GSM8K as a chat conversation."""
    messages = []
    for ex in few_shot:
        messages.append({"role": "user", "content": ex["question"]})
        messages.append({"role": "assistant", "content": f"The answer is {ex['answer']}."})
    messages.append({"role": "user", "content": question})

    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        # Fallback: plain text
        shots = ""
        for ex in few_shot:
            shots += f"Q: {ex['question']}\nA: The answer is {ex['answer']}.\n\n"
        return shots + f"Q: {question}\nA:"


def _extract_number(text: str) -> Optional[str]:
    """
    Extract the final number from a model response.
    Handles: 42, 42.5, -42, $42, 42,000, etc.
    Returns the last number-looking string found.
    """
    # Remove commas in numbers (e.g. 1,234 → 1234)
    cleaned = text.replace(",", "")
    # Find all numbers (int or float, possibly preceded by $ or -)
    numbers = re.findall(r"-?\$?\d+(?:\.\d+)?", cleaned)
    if not numbers:
        return None
    # Return last match (model typically ends with the answer)
    return numbers[-1].lstrip("$")


def _gsm8k_answer(raw: str) -> Optional[str]:
    """Extract the numeric answer from a GSM8K ground-truth string."""
    # GSM8K answers look like: "#### 72"
    match = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", raw)
    if match:
        return match.group(1).replace(",", "")
    # Fallback: last number in the string
    return _extract_number(raw)


@torch.no_grad()
def test_gsm8k(model, tokenizer, device: str, n_problems: int = 100, seed: int = 42) -> dict:
    """GSM8K 5-shot evaluation on n_problems random test problems."""
    logger.info(f"[Test 3] GSM8K 5-shot ({n_problems} problems)...")
    from datasets import load_dataset

    ds = load_dataset("gsm8k", "main", split="test", trust_remote_code=True)
    all_problems = list(ds)

    rng = random.Random(seed)
    problems = rng.sample(all_problems, min(n_problems, len(all_problems)))

    correct = 0
    total = 0
    details = []

    for i, problem in enumerate(problems):
        question = problem["question"].strip()
        ground_truth_raw = problem["answer"].strip()
        gt_answer = _gsm8k_answer(ground_truth_raw)

        prompt = _format_gsm8k_prompt(tokenizer, GSM8K_FEW_SHOT, question)
        input_ids = torch.tensor(
            [tokenizer.encode(prompt, add_special_tokens=False)[-1024:]], dtype=torch.long
        ).to(device)

        _, response = greedy_generate(
            model, tokenizer, input_ids, max_new_tokens=256, device=device
        )

        predicted = _extract_number(response)
        is_correct = predicted is not None and gt_answer is not None and predicted == gt_answer
        correct += int(is_correct)
        total += 1

        details.append({
            "question": question[:80],
            "gt": gt_answer,
            "predicted": predicted,
            "response_preview": response[:80].replace("\n", " "),
            "correct": is_correct,
        })

        if (i + 1) % 20 == 0:
            logger.info(f"  GSM8K {i+1}/{n_problems}  acc={correct/(i+1)*100:.1f}%")

    accuracy = correct / total * 100 if total > 0 else 0.0
    logger.info(f"GSM8K accuracy: {accuracy:.1f}%  ({correct}/{total})")

    return {
        "test": "gsm8k_5shot",
        "accuracy_pct": round(accuracy, 2),
        "correct": correct,
        "total": total,
        "details": details[:20],  # save first 20 for inspection
    }


# ─── Test 4: Loop utility ─────────────────────────────────────────────────────

LOOP_UTILITY_PROMPTS = [
    "If a train travels 120 km in 1.5 hours, what is its average speed?",
    "What is the sum of all integers from 1 to 100?",
    "A rectangle has area 48 and one side of length 6. What is the perimeter?",
    "Three workers can build a wall in 6 days. How long would 9 workers take?",
    "If 2x + 3 = 15, what is x?",
    "A car depreciates 20% per year. Starting at $25,000, what is it worth after 3 years?",
    "A bag has 3 red and 5 blue marbles. What is the probability of drawing 2 red?",
    "What is the derivative of f(x) = 3x² + 2x − 5?",
    "How many ways can 4 people be seated in a row?",
    "A store marks up items by 40% then offers a 20% discount. Net % change?",
    "Find the roots of x² − 5x + 6 = 0.",
    "Convert 0.375 to a fraction in lowest terms.",
    "Two numbers differ by 7 and their sum is 43. Find both numbers.",
    "A cylinder has radius 3 and height 10. What is its volume?",
    "What is 15% of 240?",
    "If log₂(x) = 5, what is x?",
    "A number increased by 30% gives 91. What is the original number?",
    "Expand (x + 3)(x − 4).",
    "What is 2⁸?",
    "How many prime numbers are less than 30?",
]


@torch.no_grad()
def test_loop_utility(model, tokenizer, device: str) -> dict:
    """
    Compare 1-loop vs 4-loop (model.total_ut_steps) on 20 reasoning prompts.
    Measures:
      - Average response length (longer structured answers = better for math)
      - Perplexity of the model on its own continuations (lower for better model)
    """
    logger.info("[Test 4] Loop utility (1-loop vs full-loop)...")

    original_ut = model.total_ut_steps

    def run_prompts(n_loops: int) -> Tuple[List[str], List[float]]:
        model.total_ut_steps = n_loops
        # Also propagate to each MoE block's router
        from src.modeling_hlomoe import HLoMoEDecoderLayer
        for layer in model.layers:
            if isinstance(layer, HLoMoEDecoderLayer):
                layer.mlp.router.total_ut_steps = n_loops

        responses = []
        ppls = []

        for prompt in LOOP_UTILITY_PROMPTS:
            messages = [{"role": "user", "content": prompt}]
            try:
                chat_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                chat_text = f"User: {prompt}\nAssistant:"

            input_ids_list = tokenizer.encode(chat_text, add_special_tokens=False)
            input_ids = torch.tensor([input_ids_list], dtype=torch.long).to(device)

            _, response = greedy_generate(
                model, tokenizer, input_ids, max_new_tokens=128, device=device
            )
            responses.append(response)

            # Perplexity of the full prompt+response as a coherence proxy
            full_text = chat_text + response
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)[-512:]
            if len(full_ids) < 8:
                ppls.append(float("nan"))
                continue
            fids = torch.tensor([full_ids[:-1]], dtype=torch.long).to(device)
            flbls = torch.tensor([full_ids[1:]], dtype=torch.long).to(device)
            out = model(input_ids=fids)
            logits = out["logits"]
            B, S, V = logits.shape
            loss = F.cross_entropy(
                logits.view(B * S, V), flbls.view(B * S), ignore_index=-100
            )
            ppls.append(math.exp(min(loss.item(), 20)))

        return responses, ppls

    responses_1, ppls_1 = run_prompts(1)
    responses_4, ppls_4 = run_prompts(original_ut)

    # Restore
    model.total_ut_steps = original_ut
    from src.modeling_hlomoe import HLoMoEDecoderLayer
    for layer in model.layers:
        if isinstance(layer, HLoMoEDecoderLayer):
            layer.mlp.router.total_ut_steps = original_ut

    # Summarise
    valid_ppls_1 = [p for p in ppls_1 if not math.isnan(p)]
    valid_ppls_4 = [p for p in ppls_4 if not math.isnan(p)]
    avg_ppl_1 = sum(valid_ppls_1) / len(valid_ppls_1) if valid_ppls_1 else float("nan")
    avg_ppl_4 = sum(valid_ppls_4) / len(valid_ppls_4) if valid_ppls_4 else float("nan")
    avg_len_1 = sum(len(r) for r in responses_1) / len(responses_1)
    avg_len_4 = sum(len(r) for r in responses_4) / len(responses_4)
    ppl_improvement = (avg_ppl_1 - avg_ppl_4) / avg_ppl_1 * 100 if avg_ppl_1 > 0 else 0.0

    logger.info(f"  1-loop  avg_ppl={avg_ppl_1:.2f}  avg_response_len={avg_len_1:.0f} chars")
    logger.info(f"  {original_ut}-loop avg_ppl={avg_ppl_4:.2f}  avg_response_len={avg_len_4:.0f} chars")
    logger.info(f"  PPL improvement from looping: {ppl_improvement:.1f}%")

    # Build diff table (first 5 prompts)
    sample_diffs = []
    for i in range(min(5, len(LOOP_UTILITY_PROMPTS))):
        sample_diffs.append({
            "prompt": LOOP_UTILITY_PROMPTS[i],
            f"response_1loop": responses_1[i][:100].replace("\n", " "),
            f"response_{original_ut}loop": responses_4[i][:100].replace("\n", " "),
            "ppl_1loop": round(ppls_1[i], 2) if not math.isnan(ppls_1[i]) else None,
            f"ppl_{original_ut}loop": round(ppls_4[i], 2) if not math.isnan(ppls_4[i]) else None,
        })

    return {
        "test": "loop_utility",
        "loops_compared": [1, original_ut],
        "avg_ppl_1loop": round(avg_ppl_1, 3),
        f"avg_ppl_{original_ut}loop": round(avg_ppl_4, 3),
        "ppl_improvement_pct": round(ppl_improvement, 2),
        "avg_response_len_1loop": round(avg_len_1, 1),
        f"avg_response_len_{original_ut}loop": round(avg_len_4, 1),
        "sample_diffs": sample_diffs,
    }


# ─── Test 5: Router entropy ───────────────────────────────────────────────────

@torch.no_grad()
def test_router_entropy(model, tokenizer, device: str, n_samples: int = 50) -> dict:
    """
    Forward 50 examples and report mean router entropy per loop.
    Flags collapsed routing (entropy < 0.5 in any MoE layer).
    """
    logger.info(f"[Test 5] Router entropy on {n_samples} examples...")
    from datasets import load_dataset
    from src.modeling_hlomoe import HLoMoEDecoderLayer

    n_moe = model.n_moe_layers
    total_ut = model.total_ut_steps
    max_entropy = math.log(64)  # max entropy for 64 experts

    # Accumulators: per (layer, depth)
    entropy_sum = torch.zeros(n_moe, total_ut)
    entropy_count = torch.zeros(n_moe, total_ut)

    # We'll collect per-layer entropy by temporarily wrapping MoE forward
    import types

    def make_capturing_forward(moe_layer_idx: int, original_forward):
        def capturing_forward(self, x, current_ut, rmoe_state, **kwargs):
            result = original_forward(x, current_ut, rmoe_state, **kwargs)
            output, router_entropy, new_state = result
            # router_entropy is a scalar tensor
            entropy_sum[moe_layer_idx, current_ut] += router_entropy.item()
            entropy_count[moe_layer_idx, current_ut] += 1
            return result
        return capturing_forward

    # Patch MoE layer forwards
    originals = {}
    moe_idx = 0
    for layer in model.layers:
        if isinstance(layer, HLoMoEDecoderLayer):
            originals[moe_idx] = layer.mlp.forward
            captured_forward = make_capturing_forward(moe_idx, layer.mlp.forward)
            layer.mlp.forward = types.MethodType(captured_forward, layer.mlp)
            moe_idx += 1

    try:
        dataset = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
            trust_remote_code=True,
        ).skip(300_000)

        sample_count = 0
        for example in dataset:
            if sample_count >= n_samples:
                break
            text = example.get("text", "")
            if not text:
                continue
            tokens = tokenizer.encode(text, add_special_tokens=True)[:512]
            if len(tokens) < 16:
                continue
            input_ids = torch.tensor([tokens], dtype=torch.long).to(device)
            model(input_ids=input_ids)
            sample_count += 1

    finally:
        # Always restore original forwards
        moe_idx = 0
        for layer in model.layers:
            if isinstance(layer, HLoMoEDecoderLayer):
                if moe_idx in originals:
                    layer.mlp.forward = originals[moe_idx]
                moe_idx += 1

    safe = entropy_count.clamp(min=1)
    mean_entropy = (entropy_sum / safe)  # (n_moe, total_ut)

    # Per-loop summary (mean over layers)
    per_loop = mean_entropy.mean(0).tolist()  # (total_ut,)
    # Per-layer mean (mean over depths)
    per_layer = mean_entropy.mean(1).tolist()  # (n_moe,)

    collapsed_layers = []
    for layer_idx in range(n_moe):
        for depth in range(total_ut):
            e = mean_entropy[layer_idx, depth].item()
            if e < 0.5:
                collapsed_layers.append({"layer": layer_idx, "depth": depth, "entropy": round(e, 4)})

    logger.info(f"  Max possible entropy (64 experts): {max_entropy:.3f}")
    for depth in range(total_ut):
        e = per_loop[depth]
        frac = e / max_entropy
        bar = "#" * int(frac * 20)
        logger.info(f"  Loop {depth}: mean_entropy={e:.3f}  [{bar:<20}] {frac*100:.0f}% of max")

    if collapsed_layers:
        logger.warning(
            f"  COLLAPSED ROUTING DETECTED in {len(collapsed_layers)} (layer, depth) pairs "
            f"(entropy < 0.5). First few: {collapsed_layers[:5]}"
        )
    else:
        logger.info("  No collapsed routing detected (all entropy >= 0.5)")

    return {
        "test": "router_entropy",
        "n_samples": sample_count,
        "max_possible_entropy": round(max_entropy, 4),
        "mean_entropy_per_loop": [round(e, 4) for e in per_loop],
        "mean_entropy_per_layer": [round(e, 4) for e in per_layer],
        "collapsed_layers": collapsed_layers,
        "routing_healthy": len(collapsed_layers) == 0,
    }


# ─── Report ───────────────────────────────────────────────────────────────────

def print_report(results: List[dict], phase: int, checkpoint: Optional[str]):
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"HLoMoE Eval Report — Phase {phase}")
    logger.info(f"Checkpoint: {checkpoint or 'none (base weights)'}")
    logger.info("=" * 60)

    for r in results:
        test = r.get("test", "unknown")

        if test == "turn_sequencing":
            status = "PASS" if r["passed"] else "FAIL"
            logger.info(
                f"  Turn Sequencing:  [{status}]  "
                f"{r['pass_count']}/{r['total']} prompts passed"
            )

        elif test == "perplexity":
            logger.info(f"  Perplexity:       {r['ppl']:.3f}  ({r['n_samples']} samples)")

        elif test == "gsm8k_5shot":
            logger.info(
                f"  GSM8K 5-shot:     {r['accuracy_pct']:.1f}%  "
                f"({r['correct']}/{r['total']})"
            )

        elif test == "loop_utility":
            loops = r["loops_compared"]
            ppl_key_multi = f"avg_ppl_{loops[1]}loop"
            logger.info(
                f"  Loop Utility:     1-loop ppl={r['avg_ppl_1loop']:.3f}  "
                f"{loops[1]}-loop ppl={r.get(ppl_key_multi, '?'):.3f}  "
                f"improvement={r['ppl_improvement_pct']:.1f}%"
            )

        elif test == "router_entropy":
            status = "HEALTHY" if r["routing_healthy"] else "COLLAPSED"
            entropy_str = " | ".join(f"{e:.3f}" for e in r["mean_entropy_per_loop"])
            logger.info(
                f"  Router Entropy:   [{status}]  per-loop=[{entropy_str}]"
            )

    logger.info("=" * 60)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="HLoMoE Evaluation Harness")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to Phase 1/2/3 checkpoint. Omit to evaluate base weights only.",
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Which phase checkpoint this is (affects LoRA application)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip GSM8K and loop utility — fast CI check (turn_seq + ppl + entropy only)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save JSON report (default: logs/eval_phase{N}_{timestamp}.json)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ppl-samples", type=int, default=500)
    parser.add_argument("--gsm8k-problems", type=int, default=100)
    parser.add_argument("--entropy-samples", type=int, default=50)
    args = parser.parse_args()

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        args.dtype
    ]

    logger.info("=" * 60)
    logger.info("HLoMoE Evaluation Harness")
    logger.info(f"  phase: {args.phase}  device: {args.device}  dtype: {args.dtype}")
    logger.info(f"  checkpoint: {args.checkpoint or 'none'}")
    logger.info(f"  quick: {args.quick}")
    logger.info("=" * 60)

    model, tokenizer = load_model(args.checkpoint, args.phase, args.device, dtype)

    results = []
    t0 = time.time()

    # Test 1: Turn sequencing (always run)
    results.append(test_turn_sequencing(model, tokenizer, args.device))

    # Test 2: Perplexity (always run)
    results.append(
        test_perplexity(model, tokenizer, args.device, n_samples=args.ppl_samples)
    )

    if not args.quick:
        # Test 3: GSM8K 5-shot
        results.append(
            test_gsm8k(model, tokenizer, args.device, n_problems=args.gsm8k_problems, seed=args.seed)
        )

        # Test 4: Loop utility
        results.append(test_loop_utility(model, tokenizer, args.device))

    # Test 5: Router entropy (always run)
    results.append(
        test_router_entropy(model, tokenizer, args.device, n_samples=args.entropy_samples)
    )

    elapsed = time.time() - t0

    # Print summary
    print_report(results, args.phase, args.checkpoint)
    logger.info(f"Total eval time: {elapsed:.0f}s")

    # Build and save JSON report
    report = {
        "phase": args.phase,
        "checkpoint": args.checkpoint,
        "device": args.device,
        "dtype": args.dtype,
        "quick": args.quick,
        "elapsed_seconds": round(elapsed, 1),
        "results": results,
    }

    if args.output:
        out_path = Path(args.output)
    else:
        timestamp = int(time.time())
        out_path = LOG_DIR / f"eval_phase{args.phase}_{timestamp}.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Report saved: {out_path}")


if __name__ == "__main__":
    main()
