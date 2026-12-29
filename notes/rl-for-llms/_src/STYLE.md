# Style guide — "RL for LLMs" notebook series

Every notebook in this series follows these rules so the series reads as one piece of work.

## Audience and voice
- Readers are professional ML researchers and engineers. Assume calculus, probability,
  PyTorch and transformers; do **not** assume RL background beyond notebook 01.
- Humane, precise, research-oriented. First-person plural ("we derive", "we will see").
  Explain *why* before *how*. Prefer crisp, scannable bullet points (with bold lead-ins)
  and short 1–2 sentence lead-in lines over long paragraphs. No hype words ("revolutionary",
  "powerful", "game-changer"), no emojis, no exclamation marks.
- State evidence honestly: quote paper results with a citation; say when evidence is mixed
  or when something is our own derivation/heuristic. Never present paper numbers as if
  measured in the notebook, and never draw invented curves.
- American spelling (normalize, optimize, behavior).
- Cite inline as a Markdown link with the arXiv ID, e.g.
  `([DAPO, arXiv:2503.14476](https://arxiv.org/abs/2503.14476))`. End with a **References** list.

## Source format and build
- Author the notebook as jupytext Markdown at `notes/rl-for-llms/_src/NN-slug.md`.
  YAML front matter at the top becomes the Quarto front matter. Code blocks fenced with
  ```` ```python ```` become code cells; everything else becomes Markdown cells.
- Build + execute: `.venv/Scripts/python notes/rl-for-llms/_src/build.py NN` (from the repo root).
  The build fails on any exception. The executed `.ipynb` lands in `notes/rl-for-llms/`.
- Render check: `quarto render notes/rl-for-llms/NN-slug.ipynb` must succeed (then delete the
  generated `docs/notes/rl-for-llms/` output; it is not committed).
- Budget: whole notebook executes in < 2 minutes on a laptop CPU; no single cell > 30 s.
  CPU only, no internet, no downloads, no files written. Seed everything.

## Front matter
```yaml
---
title: "NN · Title in sentence case"
description: "One sentence, < 160 characters, saying what the reader will understand."
date: 2026-12-07
categories: [RL for LLMs, <topic>, <topic>]
---
```

## Notebook structure (adapt section names to the topic, keep the arc)
1. Colab line + "Where we are" paragraph linking the previous/next notebook (relative links
   like `[01 · RL foundations](01-rl-foundations.ipynb)`).
2. **What you will learn** — 3–5 bullets.
3. **The problem** — what goes wrong without this idea; the dynamics it addresses.
4. **The math** — definitions and the objective in LaTeX, derived step by step, with
   intuition after each equation. Put full equations and functions on their own display
   line (`$$ ... $$`) rather than breaking them across lines inline. Use the series notation below.
5. **Implementation** — the loss/estimator in plain PyTorch, short and commented, mirroring
   the equation term by term. Where possible verify it numerically (autograd vs closed form,
   or two implementations agreeing).
6. **Experiments / visualizations** — exact computations or small real toy runs that make
   the dynamics visible. Each figure answers one question; its title states the takeaway.
7. **Trade-offs** — a pros / cons table, and when to choose this method.
8. **What to log** — the metrics that reveal whether this component is healthy, with the
   names used by TRL / verl where relevant.
9. **Pitfalls** — concrete bugs and failure modes.
10. **Key takeaways** — 3–6 bullets.
11. **References**.

Quarto callouts are allowed for asides (`::: {.callout-note}` … `:::`, also `callout-tip`,
`callout-warning`); use them sparingly (≤ 4 per notebook).

## Series notation (use consistently; mention the paper's own symbols where they differ)
| Symbol | Meaning |
|---|---|
| $x$ | prompt (papers: $q$) |
| $y=(y_1,\dots,y_T)$ | completion / response (papers: $o$); $y_i$ is the $i$-th of a group |
| $s_t=(x,y_{<t})$ | state = prompt + generated prefix; action = next token $y_t$ |
| $\pi_\theta$ | policy being trained; $\pi_{\text{old}}$ policy that sampled the batch; $\pi_{\text{ref}}$ frozen reference; $\mu$ rollout/behavior policy (inference engine) |
| $r(x,y)$, $R$ | scalar reward of a completion; $r_t$ per-token reward |
| $G$ | group size (completions per prompt) |
| $\rho_t=\pi_\theta(y_t\mid s_t)/\pi_{\text{old}}(y_t\mid s_t)$ | importance ratio (papers often write $r_t(\theta)$; we use $\rho$ to avoid clashing with reward) |
| $A_t$, $\hat A_t$ | advantage / its estimate; $V(s_t)$ value; $Q(s_t,y_t)$ action value |
| $\beta$ | KL coefficient; $\varepsilon$ clip range; $\gamma,\lambda$ discount and GAE parameter |

## Code style
- First code cell is the **setup cell** below, copied verbatim (add imports after it if needed).
- Plain PyTorch + NumPy + Matplotlib only. Readable over clever; ≤ ~40 lines per cell.
- Toy setups are welcome and should be named as such (e.g. "a 5-token toy vocabulary",
  "a synthetic batch"). Prefer exact enumeration to sampling when the space is small.
- Print results with a short label; avoid dumping large tensors.

```python
# Setup: plain PyTorch on CPU. Every number and figure below is computed here.
import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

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

## Figure rules
- Width ≤ 10 in, height ≤ 4.5 in (the page column is narrow). Prefer 1–2 panels per figure.
- Title states the takeaway ("Clip-higher keeps rare tokens learnable"), axes labelled with units.
- Colors in fixed order: BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN — the same entity keeps
  the same color across all figures of a notebook. Never cycle past six; facet instead.
- ≥ 2 series → legend; ≤ 4 series → also direct-label line ends where it helps.
- One y-axis per panel (never twin axes). Text in INK/MUTED, not series colors.
- Use MUTED dashed lines for reference values (e.g. "true gradient", "ε bounds").
- Always `plt.tight_layout(); plt.show()`.
- Interactive browser widgets (HTML/CSS/JS) live as standalone scripts in `_src/widgets/` and are loaded via `_src/widgets.py` inside a short `#| echo: false` cell (never paste large inline HTML/JS blocks into notebooks).
- After each plotted curve, briefly explain in bullets what the curve means, what its real-world logged metric is (e.g. `grad_norm`, `kl`, `frac_reward_zero_std`, pass@1), and how to diagnose healthy vs. unhealthy runs from it.
