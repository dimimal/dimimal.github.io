"""Reusable client-side interactive widgets for the RL-for-LLMs notebooks.

Each builder reads its CSS/JS assets from ``_src/widgets/`` and returns an
``IPython.display.HTML`` bundle so the executed ``.ipynb`` embeds a self-contained
interactive figure that works on static GitHub Pages (Quarto) and in Colab/Jupyter
without cluttering notebook cells with inline HTML/JS.
"""

from __future__ import annotations

from pathlib import Path
from IPython.display import HTML

ASSETS = Path(__file__).resolve().parent / "widgets"


def _bundle(markup: str, js_file: str) -> HTML:
    css = (ASSETS / "widgets.css").read_text(encoding="utf-8")
    js = (ASSETS / js_file).read_text(encoding="utf-8")
    return HTML(f"<style>{css}</style>\n{markup}\n<script>{js}</script>")


def show_sft_rl_explorer() -> HTML:
    """Interactive SFT-ceiling vs. RL starting-probability explorer (Notebook 00)."""
    markup = """
<div id="rlw-sft-rl" class="rlw-card">
  <div class="rlw-head">
    <div class="rlw-title">
      <span class="rlw-badge">Interactive</span>
      <span>SFT ceiling vs. RL starting probability</span>
    </div>
    <button type="button" class="rlw-reset" data-reset>Reset</button>
  </div>

  <div class="rlw-controls">
    <div class="rlw-ctrl">
      <label><span>Initial P("42"), p₀</span><span class="rlw-val" data-out="p0"></span></label>
      <input type="range" data-in="p0" min="-2.7" max="-0.3" step="0.02" value="-1.30">
    </div>
    <div class="rlw-ctrl">
      <label><span>Demonstrator accuracy</span><span class="rlw-val" data-out="demo"></span></label>
      <input type="range" data-in="demo" min="0.30" max="0.95" step="0.01" value="0.60">
    </div>
    <div class="rlw-ctrl">
      <label><span>Learning rate</span><span class="rlw-val" data-out="lr"></span></label>
      <input type="range" data-in="lr" min="0.10" max="1.50" step="0.05" value="0.50">
    </div>
  </div>

  <div class="rlw-metrics">
    <div class="rlw-stat">
      <div class="rlw-stat-label">SFT final P("42")</div>
      <div class="rlw-stat-num" style="color:#4c9aff" data-stat="sft"></div>
    </div>
    <div class="rlw-stat">
      <div class="rlw-stat-label">RL final P("42")</div>
      <div class="rlw-stat-num" style="color:#e06c38" data-stat="rl"></div>
    </div>
    <div class="rlw-stat">
      <div class="rlw-stat-label">Steps for RL ≥ 0.90</div>
      <div class="rlw-stat-num" data-stat="steps90"></div>
    </div>
  </div>

  <svg class="rlw-svg" viewBox="0 0 680 250" role="img" aria-label="Interactive SFT vs RL curves"></svg>
</div>
"""
    return _bundle(markup, "sft_rl.js")


def show_kl_explorer() -> HTML:
    """Interactive KL-penalty & proxy over-optimization explorer (Notebook 00)."""
    markup = """
<div id="rlw-kl" class="rlw-card">
  <div class="rlw-head">
    <div class="rlw-title">
      <span class="rlw-badge">Interactive</span>
      <span>Closed-form optimal policy π*(y | x) ∝ π_ref(y | x) exp(r / β)</span>
    </div>
    <button type="button" class="rlw-reset" data-reset>Reset</button>
  </div>

  <div class="rlw-controls">
    <div class="rlw-ctrl">
      <label><span>KL coefficient β (log scale)</span><span class="rlw-val" data-out="beta"></span></label>
      <input type="range" data-in="beta" min="-2.0" max="1.0" step="0.02" value="-0.70">
    </div>
    <div class="rlw-ctrl">
      <label><span>Proxy score on wrong "43" (vs 0.90 on "42")</span><span class="rlw-val" data-out="p43"></span></label>
      <input type="range" data-in="p43" min="0.50" max="1.20" step="0.01" value="0.95">
    </div>
  </div>

  <div class="rlw-metrics">
    <div class="rlw-stat">
      <div class="rlw-stat-label">P(correct = "42")</div>
      <div class="rlw-stat-num" style="color:#4c9aff" data-stat="p42"></div>
    </div>
    <div class="rlw-stat">
      <div class="rlw-stat-label">P(proxy favorite = "43")</div>
      <div class="rlw-stat-num" style="color:#e06c38" data-stat="p43"></div>
    </div>
    <div class="rlw-stat">
      <div class="rlw-stat-label">KL(π* ‖ π_ref) [nats]</div>
      <div class="rlw-stat-num" style="color:#22b583" data-stat="kl"></div>
    </div>
  </div>

  <div class="rlw-panels">
    <div>
      <div class="rlw-panel-title">Optimal policy π*(y | x) vs reference ticks</div>
      <svg class="rlw-svg" data-svg="bars" viewBox="0 0 330 205" role="img" aria-label="Optimal policy distribution bars"></svg>
    </div>
    <div>
      <div class="rlw-panel-title">Proxy reward vs. true P("42") across β</div>
      <svg class="rlw-svg" data-svg="curve" viewBox="0 0 330 205" role="img" aria-label="Proxy reward vs true accuracy sweep"></svg>
    </div>
  </div>
</div>
"""
    return _bundle(markup, "kl_explorer.js")
