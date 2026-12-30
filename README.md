[English](README.md) | [简体中文](README.zh-CN.md)

# CARD: Counterfactual-Augmented Reasoning and Debiasing for Stance Detection

**Code, configurations, evaluation tools and reproduction instructions are coming soon.**

This repository will provide the code, configurations, evaluation tools and reproduction instructions for the paper *Target-Specific Stance Detection with Counterfactual Rewrites and Audited Rationales*.

CARD rewrites training posts along sentiment and textual-complexity dimensions while aiming to preserve stance, audits generated rationales for bias and factual consistency, and trains a stance detector with supervised fine-tuning and direct preference optimization.

The repository does not redistribute the source datasets or derived datasets. The original datasets should be obtained from their official sources with the license and usage terms of each dataset. The repository is currently being organized. Planned contents include:

- data preparation and preprocessing scripts;
- prompt templates;
- LLaMA-Factory training configurations;
- evaluation and analysis tools;
- reproduction instructions, including API/GPU requirements and limitations.

**Reproducibility note.** The original data-construction pipeline used external models, including GPT-5-mini (rewrite generation and reasoning-chain revision), GPT-5 (sentiment filtering and pseudo-labelling), and Gemini-3-flash-preview (audit judges). GPT-5 and GPT-5-mini have been retired (service ended 2026-12-11). Using alternative models to simulate these stages cannot exactly reproduce the original data or results.

Please check back for updates.
