---
title: "00 · Why reinforcement learning for language models?"
description: "How pre-training, mid-training, SFT, and RL fit together, what the reward R actually is, and the KL-regularized objective behind modern post-training."
date: 2026-12-29
categories: [RL for LLMs, reinforcement learning, foundations]
---

[Open in Colab](https://colab.research.google.com/github/dimimal/dimimal.github.io/blob/master/notes/rl-for-llms/00-why-rl.ipynb) · Series overview: [RL for LLMs](index.qmd)

This is the first notebook in a series on reinforcement learning (RL) for large language models:

- **Scope:** Moves from first principles to current reasoning-model methods — PPO, GRPO, DAPO, Dr. GRPO, MO-GRPO, and MOPD.
- **Focus:** Emphasizes *why* each idea exists, what it trades off, and how to diagnose training health from logged metrics.
- **Reproducibility:** Every number and figure is computed live on a laptop CPU in seconds using small, exactly solvable toy problems. Paper results are quoted with citations and never redrawn as if measured here.

::: {.callout-tip appearance="simple"}
## What you will learn

- The core RL loop (policy, state, action, environment, reward) and how it maps onto language models and the four training stages (pre-training, mid-training, SFT, RL).
- What "the reward $R$" is in practice: a scalar judgment of a completion coming from humans, verifiers, judges, teachers, or environments.
- Why exact reward gradients work in a 5-token toy but break at LLM scale, and how the score-function (REINFORCE) identity resolves this.
- The KL-regularized objective $\max_\pi \mathbb{E}[r] - \beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$, why proxy rewards fail without KL, and how to read training logs.
:::

```python
#| code-fold: true
#| code-summary: "Setup & plotting style (PyTorch CPU + dark theme)"
import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

torch.manual_seed(0)
np.random.seed(0)
torch.set_printoptions(precision=4, sci_mode=False)

# Dark figure theme matched to the site; CVD-validated categorical palette.
SURFACE, INK, MUTED, GRID = "#1e2228", "#e6ebf0", "#94a0ad", "#2e343d"
BLUE, ORANGE, AQUA = "#4c9aff", "#e06c38", "#22b583"
YELLOW, MAGENTA, GREEN = "#d99b26", "#de5d8e", "#2db84d"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.75,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(
        color=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
    ),
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Noto Sans", "Segoe UI", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "axes.labelpad": 8,
    "lines.linewidth": 2.2,
    "legend.frameon": False,
    "figure.dpi": 140,
    "figure.figsize": (8.0, 3.6),
})
```

## 1. What is reinforcement learning?

Before applying RL to language models, here is the core idea in four points:

- **Trial and error, not labels:** Supervised learning tells a model the exact right answer; RL only returns a scalar **reward** saying how well an attempt went.
- **The agent–environment loop:** An **agent** uses a **policy** $\pi_\theta(a \mid s)$ to choose an **action** $a$ in a **state** $s$; the **environment** updates the state and returns a **reward** $r$. One full interaction (a game, or one LLM reply) is an **episode** ([Sutton & Barto, 2018](http://incompleteideas.net/book/the-book-2nd.html)).
- **Three classic challenges:** *Exploration vs. exploitation* (try new actions vs. repeat what worked), *credit assignment* (when reward arrives only at the end, which actions earned it?), and *on-policy data* (your own choices determine which mistakes you see).
- **Direct map to LLMs:** An LLM is a policy whose actions are tokens — Notebook [01](01-rl-foundations.ipynb) formalizes this as a token-level MDP; the diagram below gives the big picture.

```python
#| echo: false
fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.95))

def draw_loop(ax, title, top_t, top_s, bot_t, bot_s, r_lbl, l_lbl, bot_col):
    ax.set_xlim(-0.3, 10.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title(title, loc="left", pad=6, fontsize=11)

    for y, t, s, col in [(3.85, top_t, top_s, BLUE), (0.65, bot_t, bot_s, bot_col)]:
        ax.add_patch(FancyBboxPatch(
            (2.75, y), 5.3, 1.55,
            boxstyle="round,pad=0.06,rounding_size=0.22",
            facecolor="#161a20", edgecolor=col, linewidth=1.6,
        ))
        ax.text(5.40, y + 0.98, t, ha="center", va="center",
                fontsize=9.8, fontweight="semibold", color=INK)
        ax.text(5.40, y + 0.44, s, ha="center", va="center",
                fontsize=8.3, color=col)

    # Right arrow: Policy -> Environment (Action)
    ax.annotate(
        "", xy=(8.20, 1.45), xytext=(8.20, 4.60),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6,
                        connectionstyle="arc3,rad=-0.24"),
    )
    ax.text(8.85, 3.02, r_lbl, ha="left", va="center",
            fontsize=8.4, color=ORANGE, linespacing=1.3)

    # Left arrow: Environment -> Policy (State + Reward)
    ax.annotate(
        "", xy=(2.60, 4.60), xytext=(2.60, 1.45),
        arrowprops=dict(arrowstyle="->", color=AQUA, lw=1.6,
                        connectionstyle="arc3,rad=-0.24"),
    )
    ax.text(1.95, 3.02, l_lbl, ha="right", va="center",
            fontsize=8.4, color=AQUA, linespacing=1.3)

draw_loop(
    axes[0], "Classic RL loop",
    "Agent / Policy", r"$\pi_\theta(a \mid s)$",
    "Environment", "transitions & scores actions",
    "Action\n$a$", "State $s$\nReward $r$", MUTED,
)
draw_loop(
    axes[1], "Same loop for an LLM",
    "LLM Policy", r"$\pi_\theta(y_t \mid x, y_{<t})$",
    "Text + Grader", "append token; score at <EOS>",
    "Token\n$y_t$", "Prefix $(x, y_{<t})$\nReward $r(x,y)$", ORANGE,
)

plt.tight_layout()
plt.show()
```

## 2. Where RL sits in the LLM training pipeline

A modern assistant or reasoning model is built in four complementary stages — the first three imitate curated text with cross-entropy, while only the fourth learns from the model's own generated responses:

```python
#| echo: false
fig, ax = plt.subplots(figsize=(9.2, 2.55))
ax.set_xlim(0, 10)
ax.set_ylim(0, 2.8)
ax.axis("off")

stages = [
    (0.25, "1. Pre-training", "Trillions of web & code tokens",
     "World knowledge &\nlanguage fluency", BLUE),
    (2.70, "2. Mid-training", "Domain & long-context mix",
     "Math/code depth &\n32k–128k+ context", AQUA),
    (5.15, "3. SFT", "Curated (prompt, response)",
     "Assistant format &\nlearnable support", BLUE),
    (7.60, "4. RL post-training", "Prompts + reward signal",
     "Surpass imitation &\nfix own mistakes", ORANGE),
]

for i, (x, title, sub, body, col) in enumerate(stages):
    box = FancyBboxPatch(
        (x, 0.72), 2.12, 1.55,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#161a20", edgecolor=col, linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(x + 1.06, 2.02, title, ha="center", va="center",
            fontsize=10.2, fontweight="semibold", color=INK)
    ax.text(x + 1.06, 1.66, sub, ha="center", va="center",
            fontsize=8.2, color=col)
    ax.text(x + 1.06, 1.12, body, ha="center", va="center",
            fontsize=8.5, color=MUTED, linespacing=1.28)
    if i < 3:
        ax.annotate(
            "", xy=(x + 2.40, 1.50), xytext=(x + 2.18, 1.50),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4),
        )

# Regime brackets beneath the stages
ax.plot([0.28, 7.24], [0.44, 0.44], color=BLUE, lw=1.4)
ax.text(3.76, 0.18, "Imitation (next-token cross-entropy on curated text)",
        ha="center", va="center", fontsize=8.8, color=BLUE)
ax.plot([7.62, 9.72], [0.44, 0.44], color=ORANGE, lw=1.4)
ax.text(8.67, 0.18, "On-policy rollouts + reward",
        ha="center", va="center", fontsize=8.8, color=ORANGE)

ax.set_title("Four stages of modern LLM training: capacity, format, then reward optimization",
             loc="left", pad=6)
plt.tight_layout()
plt.show()
```

| Stage | Data | Objective | What it gives the model |
|---|---|---|---|
| Pre-training | Trillions of general text and code tokens | Next-token cross-entropy | Broad world knowledge, language fluency, and general representations |
| Mid-training | Curated high-quality, domain-heavy, or long-context mixtures | Continued next-token cross-entropy (often with LR decay and longer context) | Targeted domain depth (math, code, reasoning traces) and extended context length |
| Supervised fine-tuning (SFT) | Curated `(prompt, response)` demonstrations | Cross-entropy on response tokens | Instruction following, dialogue and tool formats, and reliable starting behavior |
| RL post-training | Prompts plus a **reward signal** | Maximize expected reward while staying near a reference | Refined preferences, higher correctness, and strategies beyond demonstrations |

### Mid-training: bridging general pre-training and post-training

- **When it is applied:** Between bulk pre-training and post-training — either as a dedicated annealing phase as the learning rate decays, or as continued pre-training right before SFT.
- **Why it is applied:** Post-training (SFT and RL) is far better at *eliciting and formatting* existing capabilities than teaching large bodies of new knowledge from scratch.
- **What it targets:** Higher-density, cleaner data in key domains (math, code, science, synthetic reasoning traces) and context-length extension (e.g., to 32k–128k+), giving SFT and RL a stronger base to build on (see e.g. [OLMo 2, arXiv:2501.00656](https://arxiv.org/abs/2501.00656)).

### Why SFT is indispensable

RL does not replace SFT. In practice, **SFT is the foundation that makes post-training work**:

- **Turns a text completer into an assistant:** Base and mid-trained models predict document continuations; SFT teaches instruction following, chat/turn structure, valid tool calls, refusal boundaries, and clean stopping.
- **Dense, low-variance supervision:** Every response token receives an exact cross-entropy gradient, making SFT orders of magnitude more sample-efficient than RL for teaching formats, styles, and reasoning conventions.
- **Moves probability mass into the learnable region:** RL can only reinforce outputs the policy already samples (demonstrated in Section 3).
  - Without SFT, PPO-based RLHF struggles to learn reliably ([Secrets of RLHF, arXiv:2307.04964](https://arxiv.org/abs/2307.04964)).
  - Pure RL from a base model (`DeepSeek-R1-Zero`) can elicit reasoning, but suffers from poor readability and language mixing; adding a small **cold-start SFT** stage fixes both and accelerates convergence ([DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)).

### What RL adds on top of SFT

Once pre-training, mid-training, and SFT provide a strong starting policy, RL lets the model generate its own completions and learn from a score:

- **The ceiling moves:** Imitation converges to the demonstration distribution, mistakes included. Reward optimization can exceed demonstrators wherever the reward recognizes better answers than demonstrators consistently write.
- **On-policy negative feedback:** SFT only says "produce this" on offline text; RL also says "not that" on the model's own generations, closing the gap between training and deployment.

## 3. A toy: imitation is capped, but RL needs a starting point

Consider a minimal language model: one prompt (`17 + 25 = ?`), a five-token vocabulary, and single-token answers.

- **Demonstrations (SFT):** Annotators answer `42` 60% of the time; the rest are near-misses.
- **Reward (RL):** A verifier returns $r(y) = 1$ if $y$ is `42`, else $0$.
- **Exact expectation (possible only because $|\mathcal{V}| = 5$):** We enumerate all five answers to remove sampling noise — minimizing cross-entropy to $p_{\text{demo}}$ for SFT, and maximizing the exact expected reward for RL (Section 5 shows what changes when sequences cannot be enumerated):

$$
J(\theta) = \mathbb{E}_{y\sim\pi_\theta}[r(y)] = \sum_{y} \pi_\theta(y)\,r(y).
$$

```python
answers = ["42", "41", "43", "32", "I don't know"]
demo_dist = torch.tensor([0.60, 0.20, 0.15, 0.05, 0.00])  # annotator dist
reward = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])          # verifier reward
init_logits = torch.tensor([0.5, 0.3, 0.2, 0.0, 0.8])     # starting policy

def train(objective, steps=300, lr=0.5, logits0=init_logits):
    logits = logits0.clone().requires_grad_(True)
    opt = torch.optim.SGD([logits], lr=lr)
    p_correct = []
    for _ in range(steps):
        probs = logits.softmax(-1)
        if objective == "sft":
            # Cross-entropy to the demonstration distribution
            loss = -(demo_dist * probs.clamp_min(1e-12).log()).sum()
        else:
            # Exact expected reward (all 5 answers enumerated)
            loss = -(probs * reward).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        p_correct.append(probs[0].item())
    return p_correct, logits.detach().softmax(-1)

sft_curve, sft_final = train("sft")
rl_curve, rl_final = train("rl")

fmt = lambda p: ", ".join(f"{a}: {v:.3f}" for a, v in zip(answers, p.tolist()))
print("P(answer) after SFT ->", fmt(sft_final))
print("P(answer) after RL  ->", fmt(rl_final))
```

```python
fig, ax = plt.subplots()
ax.plot(sft_curve, color=BLUE, label="SFT (imitate demonstrations)")
ax.plot(rl_curve, color=ORANGE, label="RL (maximize verifier reward)")
ax.axhline(0.60, color=MUTED, ls="--", lw=1.1)
ax.text(
    296, 0.618, "demonstrator accuracy (0.60)",
    color=MUTED, ha="right", va="bottom", fontsize=9.5,
)
ax.set(
    xlabel="training step",
    ylabel="P(correct answer)",
    ylim=(0, 1.04),
    title="Imitation converges to the demonstrator; RL keeps climbing",
)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

What this curve means and why it is useful to log:

- **Real-run equivalent:** `P(correct answer)` mirrors **mean verifier reward** or **pass@1 eval accuracy** logged over training steps against the SFT checkpoint baseline (the dashed line).
- **SFT stops at $p_{\text{demo}}$:** Imitation reproduces the annotators' distribution, near-misses included; `I don't know` dropped toward zero (`0.005`) only because it never appeared in the dataset.
- **RL breaks past the ceiling:** Crossing cleanly above the SFT baseline confirms the reward is improving the policy beyond its demonstrations (and pushing down zero-reward outputs like `I don't know`).
- **Diagnostic value:** If your RL reward curve flattens right at the SFT baseline, RL is not extracting new signal — usually due to a noisy reward, overly strong regularization (Section 6), or prompts that are already mastered or unsolvable.

### The catch: why RL still depends on SFT

**RL can only reinforce what the policy already samples:**

- In this toy, the gradient of $\mathbb{E}[r]$ with respect to the correct logit scales with $p(1 - p)$.
- If the starting probability $p$ is tiny, the gradient nearly vanishes.
- With sampled rollouts (rather than exact enumeration), the correct answer may never appear in a batch at all.

```python
fig, ax = plt.subplots()
for p0, color in [(0.30, ORANGE), (0.05, AQUA), (0.005, YELLOW)]:
    # Fix initial P("42") = p0 while keeping relative proportions of others
    rest = init_logits[1:].softmax(-1) * (1.0 - p0)
    logits0 = torch.cat([torch.tensor([p0]), rest]).log()
    curve, _ = train("rl", steps=300, logits0=logits0)
    ax.plot(curve, color=color, label=f"initial P(correct) = {p0}")

ax.set(
    xlabel="training step",
    ylabel="P(correct answer)",
    ylim=(0, 1.04),
    title="Low initial probability stalls RL — why SFT comes first",
)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

What this curve means and why it is useful to log:

- **Notice the S-shaped delay:** At $p_0 = 0.30$ (post-SFT), RL climbs immediately; at $p_0 = 0.05$, it stays nearly flat for ~20 steps before taking off; at $p_0 = 0.005$, it stalls across the entire 300-step budget.
- **What you log in real LLM runs:** Measure **initial pass@k** before launching RL and track the fraction of prompts with **zero reward variance** across rollouts (`frac_reward_zero_std` in TRL — prompts the model gets 0/G or G/G on).
- **Diagnostic value:** A flat reward curve early in RL does not automatically mean your optimizer or learning rate is wrong — the policy may simply be in the $p_0 \approx 0$ dead zone. The fix is upstream: strengthen SFT/mid-training to lift $p_0$, or filter prompts to moderate difficulty (revisited as zero-advantage groups in GRPO [05](05-grpo.ipynb) and dynamic sampling in DAPO [06](06-dapo-dr-grpo.ipynb)).

### Interactive explorer: SFT vs. RL dynamics

Drag the sliders below to vary the starting probability $p_0$ (what SFT provides), demonstrator accuracy, and learning rate. Both curves run the exact same 300-step SGD updates live in your browser:

```python
#| echo: false
try:
    from IPython.display import display
    from widgets import show_sft_rl_explorer
    display(show_sft_rl_explorer())
except ImportError:
    print("Interactive explorer renders on the web version of this notebook.")
```

## 4. What is the reward $R$?

In our toy, the reward was an exact math checker — one of five ways rewards are constructed in practice (see [Lambert, arXiv:2504.12501](https://arxiv.org/abs/2504.12501) for a broad survey). More generally, the reward $r(x, y)$ is a **scalar judgment of a full completion** $y$ given prompt $x$, typically assigned once at the end of the response:

| Reward source | Example | Signal | Main risk |
|---|---|---|---|
| Learned reward model (RLHF) | A model trained on human preference pairs scores helpfulness | Dense in value, available for any prompt | Over-optimization: the policy exploits model quirks (e.g., verbosity) |
| Verifier (RLVR, [Tülu 3](https://arxiv.org/abs/2411.15124)) | Exact-match on a math answer; unit tests for code | Binary and sparse, but grounded | Weak checkers (brittle parsers, incomplete tests) get gamed |
| LLM judge / rubric | A strong model grades against instance-specific criteria | Flexible across open-ended tasks | Judge biases (position, length, "master key" phrases) |
| Teacher model (distillation) | Per-token log-probability under a stronger model | Dense, per token | Student capability is bounded by the teacher |
| Environment outcome (agents) | Task solved in a sandbox, valid tool execution | Sparse, long horizon | Reward tampering with the environment or grader |

Three properties make this signal hard to optimize directly, and each later notebook addresses one of them:

- **Sparse and delayed:** Receiving one number after hundreds or thousands of tokens creates the *credit assignment* problem (which tokens helped and which hurt?). Value functions and advantages ([01](01-rl-foundations.ipynb), [04](04-ppo.ipynb)) and group baselines ([05](05-grpo.ipynb)) address this.
- **Only a proxy:** Any reward is an imperfect stand-in for true quality, and a strong optimizer will exploit the gap (Goodhart's law). KL regularization (Section 6), reward design ([02](02-rewards-and-kl.ipynb), [10](10-diagnostics-and-reward-design.ipynb)), and multi-objective normalization ([07](07-mo-grpo.ipynb)) control this drift.
- **Not differentiable through sampled text:** We solve this obstacle next.

## 5. Why we cannot simply backpropagate the reward

Why did `loss.backward()` work in Section 3, yet fail for real language models?

- **In Section 3's toy:** With only 5 single-token answers, we could sum over the *entire* output space $\sum_y \pi_\theta(y)\,r(y)$ and backpropagate directly through $\pi_\theta(y)$.
- **In a real LLM:** A 500-token response over a 100,000-token vocabulary has $100{,}000^{500}$ possible sequences. Enumerating the sum is impossible — we can only *sample* completions $y \sim \pi_\theta$.
- **Sampling breaks backprop:** Drawing a discrete token index carries no gradient back to the logits:

```python
logits = init_logits.clone().requires_grad_(True)
sample = torch.multinomial(logits.softmax(-1), num_samples=1)
print("sampled answer:", answers[sample.item()], "| grad_fn:", sample.grad_fn)
```

The standard solution is the **score-function** (log-derivative, or REINFORCE) identity ([Williams, 1992](https://link.springer.com/article/10.1007/BF00992696)). Whenever the reward $r(y)$ does not depend directly on $\theta$, we rewrite the gradient as an expectation over samples:

$$
\nabla_\theta\, \mathbb{E}_{y\sim\pi_\theta}[r(y)]
= \sum_y r(y)\,\nabla_\theta \pi_\theta(y)
= \sum_y r(y)\,\pi_\theta(y)\,\nabla_\theta \log \pi_\theta(y)
= \mathbb{E}_{y\sim\pi_\theta}\big[r(y)\,\nabla_\theta \log\pi_\theta(y)\big].
$$

What this identity means in intuition and in code:

- **Intuition (reward-weighted SFT on own samples):** $\nabla_\theta \log \pi_\theta(y)$ is the exact same direction SFT uses to make completion $y$ more likely. Multiplying by $r(y)$ pushes up high-reward samples, ignores zero-reward samples, and pushes *down* negative (or below-baseline) samples.
- **From 1-token toy to full LLM responses:** For a multi-token completion $y = (y_1, \dots, y_T)$, the chain rule splits the sequence log-probability into a sum over tokens:

  $$
  \log \pi_\theta(y \mid x) = \sum_{t=1}^T \log \pi_\theta(y_t \mid x, y_{<t}).
  $$

  So the single sequence reward $r(x, y)$ scales every generated token's gradient — which is why Notebook [01](01-rl-foundations.ipynb) introduces per-token credit assignment.
- **One-line PyTorch surrogate:** `loss = -(reward * logprob).mean()` produces the exact REINFORCE gradient using only sampled completions, their scalar rewards, and standard log-probabilities.
- **Seed of the entire series:** PPO, GRPO, DAPO, Dr. GRPO, and MO-GRPO all start from this line — differing in what replaces raw $r(y)$ (the *advantage*), how older samples are reweighted, and how token losses are averaged.

Let us verify the identity numerically and measure its main cost: variance.

```python
logits = init_logits.clone().requires_grad_(True)
probs = logits.softmax(-1)
true_grad = torch.autograd.grad((probs * reward).sum(), logits)[0]

def score_function_grad(n_samples, seed):
    g = torch.Generator().manual_seed(seed)
    lg = init_logits.clone().requires_grad_(True)
    logp = lg.log_softmax(-1)
    ys = torch.multinomial(
        logp.exp().detach(), n_samples, replacement=True, generator=g
    )
    surrogate = (reward[ys] * logp[ys]).mean()
    return torch.autograd.grad(surrogate, lg)[0]

print("exact gradient:        ", true_grad)
print("estimate (100k draws): ", score_function_grad(100_000, seed=0))

ns = [4, 16, 64, 256, 1024, 4096]
rel_err = [
    np.mean([
        (score_function_grad(n, s) - true_grad).norm().item()
        / true_grad.norm().item()
        for s in range(200)
    ])
    for n in ns
]
```

```python
fig, ax = plt.subplots()
ax.loglog(ns, rel_err, "o-", color=BLUE, label="REINFORCE (mean of 200 trials)")
ref = rel_err[0] * (np.array(ns) / ns[0]) ** -0.5
ax.loglog(ns, ref, "--", color=MUTED, lw=1.2, label=r"$\propto N^{-1/2}$")
ax.annotate(
    "4× samples → 2× lower error",
    xy=(256, rel_err[3]), xytext=(48, rel_err[3] * 0.48),
    color=INK, fontsize=9.2,
    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1),
)
ax.set(
    xlabel="samples per gradient estimate, N",
    ylabel="relative error vs exact gradient",
    title=r"Score-function gradients are unbiased, but error falls as $N^{-1/2}$",
)
ax.legend()
plt.tight_layout()
plt.show()
```

What this curve means and why it is useful to understand:

- **Reading the log–log slope:** A slope of $-1/2$ means **cutting gradient noise in half requires $4\times$ more rollouts**, and reducing noise $10\times$ requires **$100\times$ more rollouts**.
- **What you log in real LLM runs:** Exact gradients are intractable at scale, so you monitor their proxies — **`grad_norm`**, **reward/advantage standard deviation**, and **effective rollout batch size** (prompts × group size $G$).
- **Diagnostic value:** Spiking `grad_norm` or erratic, sawtooth reward curves signal that your rollout budget $N$ is too small for the reward variance. Because brute-force scaling of $N$ hits this $N^{-1/2}$ cost wall, variance-reduction methods (baselines, GAE critics, group normalization in GRPO) are far cheaper than buying stability with GPUs alone.

## 6. The objective: maximize reward, but stay close to where you started

Maximizing $\mathbb{E}[r]$ unconstrained is risky:

- **Proxy exploitation:** The policy drifts into regions where the reward is miscalibrated.
- **Forgetting:** It erodes the broad language competence learned during pre-training and SFT.
- **The standard safeguard** ([Ziegler et al., arXiv:1909.08593](https://arxiv.org/abs/1909.08593); [InstructGPT, arXiv:2203.02155](https://arxiv.org/abs/2203.02155)): penalize KL divergence from a frozen reference policy $\pi_{\text{ref}}$ (typically the SFT checkpoint):

$$
\max_{\pi}\;\; \mathbb{E}_{x\sim\mathcal{D}}\Big[\,\mathbb{E}_{y\sim\pi(\cdot\mid x)}\big[r(x,y)\big] \;-\; \beta\, \mathrm{KL}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)\Big].
$$

This objective admits a closed-form maximizer, which makes the role of $\beta$ transparent:

$$
\pi^*(y\mid x) \;=\; \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,\exp\!\big(r(x,y)/\beta\big).
$$

Three consequences follow directly from this formula:

- **Exponential reweighting:** The optimal policy is simply the reference policy multiplied by $\exp(r/\beta)$ and renormalized.
- **$\beta$ sets the trust budget:** Large $\beta$ holds $\pi^*$ close to $\pi_{\text{ref}}$; small $\beta$ concentrates probability mass sharply on the highest-scoring completions.
- **Support is inherited from $\pi_{\text{ref}}$:** Whenever $\pi_{\text{ref}}(y \mid x) = 0$, we also have $\pi^*(y \mid x) = 0$ regardless of how high $r(x, y)$ is. This is the formal statement of why SFT matters so much: the reference policy defines the support that RL reweights.

To see the over-optimization trade-off directly, give our toy a *flawed* proxy reward — one that slightly prefers the confident-sounding wrong answer `43` (`0.95`) over the true answer `42` (`0.90`) — and compare proxy reward, true accuracy, and KL across $\beta$:

```python
pi_ref = init_logits.softmax(-1)
true_r = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])       # true objective
proxy_r = torch.tensor([0.90, 0.30, 0.95, 0.10, 0.0])  # flawed reward model

betas = torch.logspace(-2, 1, 60)
true_score, proxy_score, kl = [], [], []
for b in betas:
    # Log-space softmax avoids float32 overflow in exp(proxy_r / b) at small b
    pi_star = (pi_ref.log() + proxy_r / b).softmax(-1)
    true_score.append((pi_star * true_r).sum().item())
    proxy_score.append((pi_star * proxy_r).sum().item())
    kl.append((pi_star * (pi_star.clamp_min(1e-12) / pi_ref).log()).sum().item())

best_idx = int(np.argmax(true_score))
best_beta = betas[best_idx].item()

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
axes[0].semilogx(betas, proxy_score, color=AQUA, ls="--", label="Proxy reward (logged)")
axes[0].semilogx(betas, true_score, color=BLUE, label="True accuracy (P(42))")
axes[0].axvline(best_beta, color=MUTED, ls=":", lw=1.1)
axes[0].scatter([best_beta], [true_score[best_idx]], color=BLUE, zorder=5, s=36)
axes[0].set(
    xlabel=r"KL coefficient $\beta$",
    ylabel="score under optimal policy",
    ylim=(0, 1.04),
    title="Proxy reward keeps rising while true accuracy collapses",
)
axes[0].legend(loc="upper right", fontsize=9)

axes[1].semilogx(betas, kl, color=ORANGE)
axes[1].axvline(best_beta, color=MUTED, ls=":", lw=1.1)
axes[1].set(
    xlabel=r"KL coefficient $\beta$",
    ylabel=r"$\mathrm{KL}(\pi^*\,\|\,\pi_{\mathrm{ref}})$ [nats]",
    title=r"Smaller $\beta$ lets the policy drift from $\pi_{\mathrm{ref}}$",
)
plt.tight_layout()
plt.show()
```

What these two curves mean and why you must log them together:

- **Proxy reward alone lies (left panel, dashed green vs. solid blue):** As $\beta \to 0$ (moving left), the logged proxy reward climbs smoothly toward `0.95` — looking like a great run — while true accuracy collapses to `0` as probability piles onto the proxy's favorite wrong answer `43`.
- **KL divergence (right panel) is your distance meter from $\pi_{\text{ref}}$:** In real runs you log **`kl`** (TRL/OpenRLHF) or **`actor/kl_loss`** (verl) alongside both training reward and held-out eval score:
  - **KL $\approx 0$ (far right):** $\beta$ is too strict (or learning rate too small); the policy stays glued to $\pi_{\text{ref}}$ and leaves gains on the table.
  - **KL rising steadily + held-out eval rising (dotted peak):** Healthy optimization zone where the policy shifts onto genuinely better responses.
  - **KL surging + proxy reward rising, but held-out eval dropping (left of peak):** Classic **reward hacking / Goodhart over-optimization** — matching the scaling-law behavior measured at scale by [Gao et al. (arXiv:2210.10760)](https://arxiv.org/abs/2210.10760).

### Interactive explorer: KL penalty $\beta$ and proxy over-optimization

Drag $\beta$ and the proxy reward assigned to the wrong answer `43` (the true answer `42` has fixed proxy reward `0.90`). Notice how the gap between the dashed proxy-reward curve and the blue true-accuracy curve vanishes when `r_proxy("43") < 0.90` and opens sharply as soon as the proxy mis-ranks the wrong answer:

```python
#| echo: false
try:
    from IPython.display import display
    from widgets import show_kl_explorer
    display(show_kl_explorer())
except ImportError:
    print("Interactive explorer renders on the web version of this notebook.")
```

::: {.callout-note}
## Not every recipe keeps the KL term

- **Verifiable rewards ($\beta = 0$):** For program-checked math or code, several modern recipes drop KL because the verifier is hard to game and the model should move far from its initialization ([DAPO, arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); TRL's GRPO trainer also defaults to $\beta = 0$.
- **Learned reward models ($\beta > 0$):** KL remains the main defense against over-optimization. Notebook [02](02-rewards-and-kl.ipynb) covers where KL enters (reward vs. loss) and how it is estimated.
:::

## 7. A map of the series

| # | Notebook | The question it answers |
|---|---|---|
| 00 | Why RL for LLMs (this one) | What RL is, how pre-training/mid-training/SFT/RL fit together, and what reward + KL objective RL optimizes? |
| 01 | [RL foundations on tokens](01-rl-foundations.ipynb) | How do returns, values, advantages, and baselines turn one reward into a per-token learning signal? |
| 02 | [Rewards and KL](02-rewards-and-kl.ipynb) | How are reward models trained, and how should the KL penalty be placed and estimated? |
| 03 | [Loss masking](03-loss-masking.ipynb) | Which tokens should receive gradient, and what breaks when the mask is wrong? |
| 04 | [PPO](04-ppo.ipynb) | How do we reuse samples safely, and what does a critic buy us? |
| 05 | [GRPO](05-grpo.ipynb) | Can a group of samples replace the critic? |
| 06 | [DAPO and Dr. GRPO](06-dapo-dr-grpo.ipynb) | Which details of GRPO bias training, and how do we fix them? |
| 07 | [MO-GRPO](07-mo-grpo.ipynb) | What goes wrong when we add several rewards together? |
| 08 | [On-policy distillation and MOPD](08-on-policy-distillation-mopd.ipynb) | How do we use teachers as a dense reward, and merge several of them? |
| 09 | [Sync vs async RL](09-sync-vs-async.ipynb) | How do we keep GPUs busy without training on stale data? |
| 10 | [Diagnostics and reward design](10-diagnostics-and-reward-design.ipynb) | What do we log, how do we read it, and how do we design rewards per task? |

### Shared notation

Papers differ in their symbols, so we fix one consistent convention across the series and note each paper's own notation where it differs:

| Symbol | Meaning |
|---|---|
| $x$ | prompt (papers often write $q$) |
| $y=(y_1,\dots,y_T)$ | completion (papers often write $o$); $y_i$ is the $i$-th completion in a group |
| $s_t=(x,y_{<t})$ | state: prompt plus generated prefix; the action is the next token $y_t$ |
| $\pi_\theta,\ \pi_{\text{old}},\ \pi_{\text{ref}},\ \mu$ | policy being trained; policy that sampled the batch; frozen reference; inference-engine policy |
| $r(x,y)$, $R$ | scalar reward of a completion; $r_t$ for a per-token reward |
| $G$ | group size: completions sampled per prompt |
| $\rho_t$ | importance ratio $\pi_\theta(y_t\mid s_t)/\pi_{\text{old}}(y_t\mid s_t)$ (papers often write $r_t(\theta)$) |
| $A_t,\ V(s_t),\ Q(s_t,y_t)$ | advantage, state value, action value |
| $\beta,\ \varepsilon,\ \gamma,\ \lambda$ | KL coefficient, clip range, discount factor, GAE parameter |

## Key takeaways

- **RL is trial-and-error learning mapped directly to tokens:** An LLM acts as a policy $\pi_\theta(y_t \mid x, y_{<t})$ whose actions are tokens inside an episode scored at the end — sitting as the fourth stage after pre-training, mid-training, and SFT.
- **SFT is what makes RL practical:** Without SFT to shape the assistant interface, supply dense token-level supervision, and lift initial probability ($p_0$), RL gradients vanish or produce poorly formatted outputs.
- **RL breaks the imitation ceiling:** Wherever a reward recognizes better answers than demonstrators consistently write, RL surpasses SFT and learns from negative feedback on its own mistakes.
- **The reward is both specification and proxy:** Its source (reward model, verifier, judge, teacher, environment) sets how dense, trustworthy, and hackable it is.
- **Score-function gradients unlock discrete rewards at the cost of variance:** Because real LLMs cannot enumerate $V^T$ sequences, $\nabla\mathbb{E}[r] = \mathbb{E}[r\,\nabla\log\pi]$ acts as reward-weighted SFT on sampled rollouts — but estimation error falls only as $N^{-1/2}$.
- **Always log proxy reward, held-out eval, and reference KL together:** The closed-form optimum $\pi^* \propto \pi_{\text{ref}}\exp(r/\beta)$ preserves the support of $\pi_{\text{ref}}$, while reference KL (`kl` / `actor/kl_loss`) tracks how aggressively the policy is exploiting an imperfect proxy.

## References

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.), MIT Press, 2018, [online edition](http://incompleteideas.net/book/the-book-2nd.html).
- Williams, *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, [Machine Learning 8, 1992](https://link.springer.com/article/10.1007/BF00992696).
- Ziegler et al., *Fine-Tuning Language Models from Human Preferences*, [arXiv:1909.08593](https://arxiv.org/abs/1909.08593).
- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT), [arXiv:2203.02155](https://arxiv.org/abs/2203.02155).
- Gao, Schulman, Hilton, *Scaling Laws for Reward Model Overoptimization*, [arXiv:2210.10760](https://arxiv.org/abs/2210.10760).
- Zheng et al., *Secrets of RLHF in Large Language Models Part I: PPO*, [arXiv:2307.04964](https://arxiv.org/abs/2307.04964).
- Lambert et al., *Tülu 3: Pushing Frontiers in Open Language Model Post-Training* (RLVR), [arXiv:2411.15124](https://arxiv.org/abs/2411.15124).
- OLMo Team, *2 OLMo 2 Furious* (mid-training), [arXiv:2501.00656](https://arxiv.org/abs/2501.00656).
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, [arXiv:2501.12948](https://arxiv.org/abs/2501.12948).
- Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476).
- Lambert, *Reinforcement Learning from Human Feedback* (book), [arXiv:2504.12501](https://arxiv.org/abs/2504.12501).
