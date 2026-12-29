# RL for LLMs — teaching notebook series (design)

Date: 2026-12-07 · Branch: `notes/rl-for-llms`

## Intent
A teaching series for professional researchers that explains reinforcement learning for
language models step by step: what the reward is and why we optimize it, the value
function and advantages, PPO, GRPO and its successors (DAPO, Dr. GRPO, MO-GRPO, MOPD),
loss masking, sync vs async training, and — above all — how to design rewards and what
to log to understand a training run. Voice: humane, precise, research-oriented.

## Goals
- Phase 1 (this branch): explanatory Jupyter notebooks that render on dimimal.github.io
  (Quarto `notes/` section). Each covers: the problem a method solves, the math, a
  plain-PyTorch implementation of the loss, exact numeric demonstrations and plots,
  pros/cons/trade-offs, what to log, pitfalls, references.
- Phase 2 (later, Colab): TRL / plain-PyTorch training experiments on Qwen2.5-0.5B, each
  mapped back to a phase-1 notebook.

## Non-goals / anti-goals
- No model training in phase 1; no GPU; no downloads.
- No fabricated curves: every figure is produced by code in the notebook (exact
  computation or a real toy run). Paper results are quoted with citations, never redrawn
  as if measured here.
- No wrappers hiding the math in phase 1 (TRL appears only as a mapping table).

## Approaches considered
1. Math + simulated curves only — rejected: dynamics plots would be invented.
2. Math + tiny from-scratch training on CPU — kept as the method for phase-1 demos.
3. Real pretrained model with TRL — chosen by the user for phase 2 (Colab).

## Structure
`notes/rl-for-llms/`
- `index.qmd` — series landing page (listing of the notebooks, reading order).
- `NN-*.ipynb` — executed notebooks (committed with outputs; Quarto renders without executing).
- `_src/NN-*.md` — jupytext Markdown sources; `_src/build.py` converts + executes them.
- `_src/STYLE.md` — voice, notation, figure and structure rules shared by all notebooks.

| # | Notebook |
|---|---|
| 00 | Why RL for LLMs: SFT vs RL, what the reward is, the KL-regularized objective |
| 01 | RL foundations on tokens: MDP, return, V/Q/A, REINFORCE, baselines, GAE |
| 02 | Rewards & KL: reward models (Bradley–Terry), KL placement, k1/k2/k3 estimators |
| 03 | Loss masking: assistant-only tokens, tool outputs, padding/EOS/truncation |
| 04 | PPO: clipped surrogate, value loss, four-model setup |
| 05 | GRPO: group-relative advantages, zero-variance groups, relation to RLOO |
| 06 | DAPO & Dr. GRPO: clip-higher, dynamic sampling, token-level loss, overlong shaping, biases |
| 07 | MO-GRPO: multi-objective rewards and per-reward normalization (+ GDPO) |
| 08 | On-policy distillation and MOPD |
| 09 | Sync vs async RL: staleness, decoupled PPO, importance correction, train–inference mismatch |
| 10 | Diagnostics & reward design: what to log, failure signatures, task-by-task reward guide |

## Decisions (Claude's calls, correctable)
- One notebook per topic; self-contained (shared style cell copied in each, no helper module) so each opens alone in Colab.
- Dark figure theme matched to the site's Quarto `slate` theme; palette validated for CVD.
- Main Notes listing shows the series landing page; the landing page lists the notebooks.
- American spelling.

## Research basis
Verified notes (with arXiv IDs) compiled for this series: foundations/PPO/GRPO, GRPO
variants (MO-GRPO = Ichihara et al. arXiv:2509.22047; MOPD = Xiaomi MiMo-V2-Flash
arXiv:2601.02780 and arXiv:2606.30406), systems/diagnostics/rewards.
