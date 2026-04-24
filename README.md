# HLoMoE — Hybrid Looped Mixture-of-Experts

**Status: shelved pending training budget (as of 2026-04-23).**

Research prototype fusing ByteDance's **Ouro-2.6B** universal/looped transformer
with **OLMoE**'s 64-expert sparse MoE, routed by a GRU-based router that
threads state across loop passes.

## Read these in order

| Doc | What's in it |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | How the hybrid works, layer layout, routing mechanism |
| [`TRAINING_PLAN.md`](TRAINING_PLAN.md) | 3-phase curriculum, datasets, hyperparameters, budget sketch |
| [`RISKS.md`](RISKS.md) | **Read before resuming.** 5 silent bugs found in audit |
| [`REPRODUCE.md`](REPRODUCE.md) | Setup, pre-flight test ladder, launch commands |
| [`TIER2_RUNBOOK.md`](TIER2_RUNBOOK.md) | **Cheapest proof-of-concept** — ~$30–80, 100 M tokens, vs-random ablation |

## Current state

- Model forward pass verified end-to-end.
- Phase 1 smoke test (10 steps) completed — insufficient to evaluate learning.
- Production training data not yet tokenized.
- Five silent risks / bugs documented — fix before committing to real training.

## Why shelved

Training the full three-phase curriculum is a low-to-mid five-figure GPU bill.
Paused until budget is secured. Code, data pipeline plans, and risk analysis
are all captured here so the project can be picked up cleanly by someone with
compute.
