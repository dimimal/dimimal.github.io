# 02 — Advanced GRPO variants (research notes, verified Dec 2026)

Sources were read from arXiv HTML/abstract pages, the TRL GitHub source (`main` = 1.20.0.dev0; latest PyPI release 1.19.0, uploaded 2026-11-25) and TRL release notes. Items I could not confirm in a primary source are marked **UNVERIFIED**. Notation: $q$ prompt, $o_i$ the $i$-th of $G$ sampled completions, $r_{i,t}(\theta)=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\theta_{old}}(o_{i,t}\mid q,o_{i,<t})$.

**Baseline (vanilla GRPO, as written in Dr. GRPO Eq. 3, β=0):**
$$
\mathcal J_{\text{GRPO}}=\mathbb E\Big[\tfrac1G\sum_{i=1}^G\tfrac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\big(r_{i,t}\hat A_{i,t},\ \text{clip}(r_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t}\big)\Big],\quad
\hat A_{i,t}=\frac{R_i-\text{mean}(\{R_j\})}{\text{std}(\{R_j\})}
$$
(DeepSeekMath's original also subtracts $\beta\,\mathbb D_{KL}[\pi_\theta\|\pi_{ref}]$.)

---

## 0. The zero-advantage-group problem (context for everything below)

If all $G$ completions for a prompt receive the same reward (all correct or all wrong), then $R_i-\text{mean}=0$ for every $i$, so $\hat A_{i,t}=0$ and the prompt contributes **no policy gradient** (with std-normalisation it is $0/0$; implementations add an epsilon, TRL uses `+1e-4`, so the result is 0). DAPO calls this the **"gradient-decreasing problem"**: as the model improves, more prompts become all-correct, the effective batch shrinks, and gradient variance rises. Consequences: (a) wasted rollout compute; (b) with token-sum losses normalised by *all* tokens in the batch, zero-advantage tokens still enter the denominator, diluting the step size (my analysis, not a paper claim). Remedies: DAPO's dynamic sampling (over-sample and filter), curriculum/difficulty filtering offline, larger $G$. TRL logs this as the metric `frac_reward_zero_std` but has **no built-in dynamic-sampling filter** in `GRPOTrainer` (no "dynamic sampling" or oversampling option found in `grpo_trainer.py`/`grpo_config.py` on `main`).

---

## 1. DAPO — Decoupled Clip and Dynamic sAmpling Policy Optimization

**Citation.** Qiying Yu (project lead), Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, … (ByteDance Seed; Tsinghua AIR; HKU). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, arXiv:2503.14476 (v1 March 2025; v2 20 May 2025). Built on verl; dataset DAPO-Math-17K (17K prompts, integer answers).

**Problem.** Naive GRPO on long-CoT RL (Qwen2.5-32B base) suffers entropy collapse, reward noise from truncation, length/entropy blow-up and the gradient-decreasing problem; it reached only 30 on AIME24 vs DeepSeek's 47.

**Exact objective (paper Eq. 12, no KL):**
$$
\mathcal J_{\text{DAPO}}(\theta)=\mathbb E_{(q,a)\sim\mathcal D,\{o_i\}\sim\pi_{\theta_{old}}}\Bigg[\frac{1}{\sum_{i=1}^G|o_i|}\sum_{i=1}^G\sum_{t=1}^{|o_i|}\min\Big(r_{i,t}(\theta)\hat A_{i,t},\ \text{clip}\big(r_{i,t}(\theta),1-\varepsilon_{low},1+\varepsilon_{high}\big)\hat A_{i,t}\Big)\Bigg]
$$
$$
\text{s.t.}\quad 0<\big|\{o_i\mid \texttt{is\_equivalent}(a,o_i)\}\big|<G,\qquad \hat A_{i,t}=\frac{R_i-\text{mean}(\{R_i\})}{\text{std}(\{R_i\})}
$$
Reward is rule-based: $+1$ if equivalent to ground truth, $-1$ otherwise (plus the length term below).

**The four techniques (+ KL removal):**

1. **Clip-Higher.** Decouple the clip range; raise only the upper bound. Rationale (paper's example): with $\epsilon=0.2$, a token with old prob 0.01 can only rise to ≈0.012 per update, while one with prob 0.9 has bound 1.08 (effectively unconstrained), so the upper clip suppresses low-probability "exploration" tokens and drives entropy collapse. $\varepsilon_{low}$ is kept at 0.2 because raising it would push low-probability tokens to zero. **Values: $\varepsilon_{low}=0.2$, $\varepsilon_{high}=0.28$.**
2. **Dynamic Sampling.** "Over-sample and filter out prompts with the accuracy equal to 1 and 0"; keep sampling until the batch is full of prompts with $0<\#\text{correct}<G$. Paper claims the extra sampling does not significantly slow training and convergence takes fewer steps. Cost: variable, unbounded generation per step (practical systems cap retries).
3. **Token-Level Policy Gradient Loss.** Replace $\frac1G\sum_i\frac1{|o_i|}\sum_t$ with $\frac{1}{\sum_i|o_i|}\sum_i\sum_t$. With sample-level averaging every sequence gets equal total weight, so each token of a long response gets less weight: high-quality long reasoning is under-learned, and long gibberish/repetitive responses are under-penalised, which "leads to an unhealthy increase in entropy and response length". Token-level averaging makes each token count equally.
4. **Overlong Reward Shaping.** First, **Overlong Filtering**: mask the loss of truncated samples (penalising truncation injects reward noise because sound-but-long reasoning gets punished). Then **Soft Overlong Punishment** (Eq. 13), added to the correctness reward:
$$
R_{\text{length}}(y)=\begin{cases}0,& |y|\le L_{\max}-L_{\text{cache}}\\[2pt]\dfrac{(L_{\max}-L_{\text{cache}})-|y|}{L_{\text{cache}}},& L_{\max}-L_{\text{cache}}<|y|\le L_{\max}\\[6pt]-1,& L_{\max}<|y|\end{cases}
$$
   Values: expected max 16,384 tokens, cache $L_{cache}=4{,}096$, hard cap $L_{\max}=20{,}480$.
5. **KL removed.** In long-CoT training "the model distribution can diverge significantly from the initial model", so the RLHF-style restriction is deemed unnecessary.

**Hyperparameters (paper).** AdamW, constant LR $10^{-6}$, linear warm-up 20 rollout steps; 512 prompts × 16 responses per rollout; mini-batch 512 → 16 gradient updates per rollout; max generation 20,480.

**Empirical claims.** AIME24 avg@32 = 50 with Qwen2.5-32B base, vs 47 for DeepSeek-R1-Zero-Qwen-32B, using 50% of the training steps. Ablation: naive GRPO 30 → +overlong filtering 36 → +clip-higher 38 → +soft overlong punishment 41 → +token-level loss 42 → +dynamic sampling 50.

**Pros.** Each piece is simple, cheap and orthogonal; strong open recipe and data. **Cons.** Dynamic sampling makes per-step cost unpredictable; token-level normalisation makes the gradient scale depend on batch token count (and still has a mild length coupling across sequences); no KL means nothing restrains drift (fine for verifiable math, riskier for RLHF-style rewards); $\varepsilon_{high}$ is extra tuning (MiniMax found Clip-Higher less effective with many off-policy updates, see CISPO).

---

## 2. Dr. GRPO — "GRPO Done Right"

**Citation.** Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, Min Lin (Sea AI Lab, NUS, SMU). *Understanding R1-Zero-Like Training: A Critical Perspective*, arXiv:2503.20783 (v1 March 2025, v2 6 Oct 2025). Code/model: Oat, Oat-Zero. Venue: COLM 2025 is commonly cited — **UNVERIFIED** (not stated on the arXiv page).

**The two biases (both terms highlighted in red in the paper's Eq. 3):**
- **Response-level length bias** from $1/|o_i|$: for positive advantage, shorter correct responses get larger per-token updates (favouring brevity when correct); for negative advantage, longer incorrect responses are penalised less per token, so the policy drifts toward **longer wrong answers**.
- **Question-level difficulty bias** from dividing by $\text{std}(\{R_j\})$: questions whose rewards are nearly all-0 or all-1 (low std) get up-weighted; because the normalisation is per question, questions are weighted unequally.

**Corrected objective.** Remove both terms; normalise the token sum by a *constant* (the paper's code uses `/ MAX_TOKENS`, i.e. the generation budget):
$$
\mathcal J_{\text{Dr.GRPO}}=\mathbb E\Big[\tfrac1G\sum_{i=1}^G\sum_{t=1}^{|o_i|}\min\big(r_{i,t}\tilde A_{i,t},\ \text{clip}(r_{i,t},1-\epsilon,1+\epsilon)\tilde A_{i,t}\big)\Big]\ \ (\text{÷ constant } L_{\max}),\qquad \tilde A_{i,t}=R_i-\text{mean}(\{R_j\})
$$
$\tilde A$ equals the RLOO advantage up to a factor $G/(G-1)$, i.e. Dr. GRPO recovers an unbiased PPO/REINFORCE-with-baseline objective.

**Empirical claims.** GRPO "tends to continually generate longer responses even when the reward improvement slows down"; Dr. GRPO keeps length from growing wildly, sharply reduces the length of *incorrect* responses (less "overthinking"), and gives better token efficiency at equal accuracy. Oat-Zero-7B (Qwen2.5-Math-7B + Dr. GRPO, 27 h on 8×A100 per the paper's abstract — **UNVERIFIED detail**) reaches 43.3% AIME24 (AMC 62.7, MATH500 80.0, Minerva 30.1, OlympiadBench 41.0, avg 51.4). Side findings relevant to teaching: Qwen2.5 base models answer best with *no* template (hypothesised pre-training on Q-A concatenations); "aha"/self-reflection already appears in base models incl. DeepSeek-V3-Base and is not positively correlated with accuracy in R1-Zero. Implication: part of the celebrated R1-Zero length growth is an optimisation artefact of the $1/|o_i|$ term.

**Pros.** Unbiased; removes a confound when interpreting length growth; trivially implementable. **Cons.** Without std normalisation the advantage scale depends on reward scale (must tune LR/reward magnitude; the GDPO paper reports GRPO without std normalisation reached 0% correct-format rate in its multi-reward tool-calling experiment — i.e., not universally better); constant normaliser makes gradient magnitude depend on how much of the budget is used.

---

## 3. MO-GRPO — Multi-Objective GRPO

**Canonical paper.** Yuki Ichihara, Yuu Jinnai, Tetsuro Morimura, Mitsuki Sakamoto, Ryota Mitsuhashi, Eiji Uchibe. *MO-GRPO: Mitigating Reward Hacking of Group Relative Policy Optimization on Multi-Objective Problems*. arXiv:2509.22047 (v1 26 Sep 2025; v2 9 Jan 2026, "fixed the equation 1's typo"). Published in **TACL vol. 14 (2026), pp. 1867–1882** (ACL Anthology 2026.tacl-1.84). Affiliations not shown on arXiv (authors are associated with CyberAgent / OIST / ATR — **UNVERIFIED**).

**Your hypothesis is confirmed**: MO-GRPO normalises *each reward component separately* (by its group mean/std) *before* summing.

**Problem.** With $K$ rewards, GRPO sums first then normalises:
$$A_g=\frac{\sum_{i=1}^K R_i(q,o_g)-\text{mean}_{\mathbf o}\big(\sum_i R_i\big)}{\text{std}_{\mathbf o}\big(\sum_i R_i\big)}$$
Theorem 1: $\text{Corr}(R_i,A_g)=(\sigma_i^2+X)/(\sigma\sigma_i)$ with $X=\sum_{j\ne i}\text{Cov}(R_i,R_j)$, which for uncorrelated rewards is $\sigma_i/\sigma$ — the advantage is dominated by the **highest-variance reward**, so GRPO optimises it at the expense of the others ("reward hacking"). Example: En→Ja translation with BLEURT + a Japanese readability score; GRPO raised readability by avoiding difficult words and eventually dropping Japanese characters.

**MO-GRPO advantage (Eq. 5):**
$$
A_g^{\text{MO}}=\sum_{i=1}^K\frac{R_i(q,o_g)-\text{mean}_{\mathbf o}\big(R_i(q,\mathbf o)\big)}{\text{std}_{\mathbf o}\big(R_i(q,\mathbf o)\big)}
$$
Unweighted sum, no renormalisation after summing in the equation (the Appendix J code divides by $\sqrt K$ for $K=2$ and adds 1e-6 to each std — a constant rescale). The rest of the GRPO surrogate is unchanged. Theorem 2/Corollary 1: for uncorrelated rewards $\text{Corr}(R_i,A^{\text{MO}})=1/\sqrt K$ for every $i$ (equal contribution). Proposition 1: invariant to positive affine transforms of each reward individually (GRPO is not).

**Empirical claims.** Bandit (50 arms) and MO-Reacher: MO-GRPO beats GRPO and Dr. GRPO (MO-Reacher total reward 1.48 vs 1.29 vs 1.10). WMT En-Ja (Llama): GRPO BLEURT 0.60 / readability 0.90 / GPT-judge win 35.6% vs MO-GRPO 0.66 / 0.69 / 68.8% — i.e., GRPO "wins" the hackable metric while losing quality. En-Zh (Llama) GPT win 33.2% → 71.7%. Instruction following (AlpacaFarm) is roughly a wash (RM 5.81 GRPO vs 5.51 MO-GRPO, length 0.36 vs 0.44). Hyperparameters (WMT): LR 2e-6, G=8, β=0.04, temp 0.7, 3 epochs. Authors note no validation beyond 2-objective real tasks.

**Pros.** One-line change, no manual reward-weight tuning, scale-invariant per reward. **Cons.** Equalises influence regardless of importance unless you add weights; a near-constant reward in a group (std→0) gets amplified noise (the same difficulty bias Dr. GRPO criticises, now per-reward); doesn't address correlated rewards or true Pareto trade-offs.

**Other papers using similar names / same idea:**
- **GDPO** (Shih-Yang Liu et al., NVIDIA, arXiv:2601.05242, Jan 2026) — *same core idea*, independently motivated by "advantage collapse" (distinct reward combinations mapping to identical advantages under sum-then-normalise). Per-reward group normalisation, (optionally weighted) sum, **then batch-wise normalisation**: $\hat A_{\text{sum}}=(A_{\text{sum}}-\text{mean}_{\text{batch}})/(\text{std}_{\text{batch}}+\epsilon)$. Does not cite MO-GRPO. Reports gains on tool calling, math (e.g., DeepSeek-R1-1.5B AIME 23.1→29.4) and coding. **This is the variant TRL implements.**
- "Optimizing Safe and Aligned Language Generation: A Multi-Objective GRPO Approach" (HydroX AI, arXiv:2503.21819, Mar 2025) — a multi-label reward-regression model used with GRPO; sometimes called "multi-objective GRPO" but not the MO-GRPO method. The canonical "MO-GRPO" is Ichihara et al.

---

## 4. MOPD — Multi-Teacher On-Policy Distillation

**What it is (confirmed).** Introduced in **MiMo-V2-Flash Technical Report**, LLM-Core Xiaomi, arXiv:2601.02780 (submitted 6 Jan 2026; Xiaomi's page dated 8 Jan 2026; model release Dec 2025 — **UNVERIFIED**). Generalised in a standalone paper: Wenhan Ma, Jianyu Wei, Liang Zhao, …, Zhifang Sui, Fuli Luo (Peking University + Xiaomi LLM-Core), *MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training*, arXiv:2606.30406 (29 Jun 2026). No other "MOPD" meaning was found in LLM-RL literature. NVIDIA NeMo RL ships an implementation (docs: "Multi-Teacher On-Policy Distillation (MOPD)").

**Background: on-policy distillation.**
- **GKD** (Agarwal, Vieillard, Zhou, Stanczyk, Ramos, Geist, Bachem; arXiv:2306.13649; ICLR 2024). Token-level divergence $D(p_T\|p_S)(y|x)=\frac1{L_y}\sum_n D(p_T(\cdot|y_{<n},x)\|p_S(\cdot|y_{<n},x))$; generalised JSD $D_{JSD(\beta)}(P\|Q)=\beta\,\text{KL}(P\|M)+(1-\beta)\text{KL}(Q\|M)$, $M=\beta P+(1-\beta)Q$; objective $\mathcal L_{GKD}=(1-\lambda)\mathbb E_{(x,y)\sim(X,Y)}[D]+\lambda\,\mathbb E_{x}\mathbb E_{y\sim p_S}[D]$ with student-data fraction $\lambda$. No backprop through sampling. Best divergence is task-dependent; with RL they recommend reverse KL or JSD(0.9).
- **Qwen3 Technical Report** (arXiv:2505.09388, §4.5 Strong-to-Weak Distillation): off-policy then on-policy distillation from Qwen3-32B / Qwen3-235B-A22B minimising KL on student samples. Qwen3-8B: RL 67.6 AIME24 at 17,920 GPU-h vs on-policy distillation 74.4 at 1,800 GPU-h (AIME25 55.5 vs 65.5; pass@64 also improves only with distillation).
- **Thinking Machines "On-Policy Distillation"** (Kevin Lu et al., 27 Oct 2025). Per-token reverse KL $\text{KL}(\pi_\theta\|\pi_T)$ on student samples used as a per-token reward; advantage $=-\big(\log\pi_\theta(y_t)-\log\pi_T(y_t)\big)$ for the *sampled* token only (teacher needs only `compute_logprobs`), discount factor 0, plugged into the standard RL importance-sampling loss. Claims: reproduces Qwen3's result (~70% AIME24 in ~150 steps), 9–30× cheaper than RL; useful for recovering instruction-following after domain mid-training.

**MOPD pipeline (MiMo-V2-Flash §4).** (1) SFT; (2) train **domain-specialised teachers** independently (RL for math, reasoning, code, search, tool use, safety; some SFT teachers); (3) the student samples on-policy and each prompt is distilled from **the teacher of that prompt's domain** (hard routing — no ensembling/averaging of teachers; NeMo RL docs: "each group is scored by exactly one teacher").

**Equations (MiMo-V2-Flash Eqs. 5, 7–9):**
$$
\mathcal L_{\text{reverse-KL}}=-\mathbb E_{x\sim\mathcal D,\,y_t\sim\pi_\theta}\log\frac{\pi_{\text{domain}_x}(y_t|x,y_{<t})}{\pi_\theta(y_t|x,y_{<t})}
$$
$$
\mathcal L_{\text{MOPD}}(\theta)=-\mathbb E_{x,\,y\sim\mu_\theta}\Big[\frac1{|y|}\sum_{t=1}^{|y|}w_t\,\hat A_{\text{MOPD},t}\log\pi_\theta(y_t|x,y_{<t})\Big],\quad
w_t=\begin{cases}\text{sg}\big[\pi_\theta/\mu_\theta\big]&\epsilon_{low}\le\pi_\theta/\mu_\theta\le\epsilon_{high}\\0&\text{otherwise}\end{cases}
$$
$$
\hat A_{\text{MOPD},t}=\text{sg}\Big[\log\frac{\pi_{\text{domain}_x}(y_t|x,y_{<t})}{\pi_\theta(y_t|x,y_{<t})}\Big]+\alpha\,\hat A_{\text{ORM}}
$$
$\mu_\theta$ is the inference-engine (rollout) policy; $w_t$ is a truncated/masked train–inference importance weight (IcePop-style, cites Zhao et al. 2025). $\hat A_{\text{ORM}}$ is by default the GRPO group advantage, so **outcome rewards are combined additively with the dense per-token distillation advantage**. The value of $\alpha$ is **not given** in the report (**UNVERIFIED**).

The standalone MOPD paper (2606.30406) uses *no* ORM term: advantage $\text{sg}[\log\pi_{\phi_d}-\log\pi_\theta]$ clipped to $[-A_{\max},A_{\max}]$ ($A_{\max}=5$), or a top-k ($k=64$) full-distribution reverse-KL variant with a truncation-bias correction; batch 2048, one rollout per prompt, no dynamic sampling.

**Empirical claims.** MiMo-V2-Flash: student "matches or exceeds the strongest teacher in most domains" — e.g., AIME25 89.3→94.1 (best teacher 93.9), HMMT Feb-25 76.9→84.4 (teacher 82.6); regressions: BrowseComp 45.4 vs teacher 51.7, Arena-Hard creative writing 90.1→86.2, SWE-Bench Verified −0.8 vs teacher. MOPD paper (Qwen3-30B-A3B, Math/IF/SWE): normalised score 0.937 vs Mix-RL 0.882, Off-Policy Finetune 0.824, Cascade RL 0.775, Param-Merge (task arithmetic) 0.857; a stronger *external* teacher (Qwen3-235B) hurt (higher initial KL, entropy drop, top-k variant diverged) — same-origin teachers matter.

**Pros.** Decouples domain teams (teachers trained in parallel), dense per-token credit assignment, avoids cross-domain interference of mixed/cascade RL, cheap (teacher only scores sampled tokens). **Cons.** Need to train and serve $N$ teachers (memory/nodes); student capped near teacher quality unless ORM term added; requires shared tokenizer/vocab; routing requires domain labels per prompt; reverse KL is mode-seeking (diversity loss).

---

## 5. Brief context methods

**GSPO** — Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, … (Qwen, Alibaba), *Group Sequence Policy Optimization*, arXiv:2507.18071 (July 2025). Argues GRPO's per-token ratios are a misapplication of importance sampling (one sample per token position → no real distribution correction), producing length-growing, clipping-amplified noise and collapse, especially in MoE (≈10% of activated experts change per update for Qwen3-30B-A3B, previously patched by "Routing Replay"). Principle: "the unit of optimization objective should match the unit of reward." Objective:
$$
\mathcal J_{\text{GSPO}}=\mathbb E\Big[\tfrac1G\sum_i\min\big(s_i(\theta)\hat A_i,\ \text{clip}(s_i(\theta),1-\epsilon,1+\epsilon)\hat A_i\big)\Big],\quad s_i(\theta)=\Big(\tfrac{\pi_\theta(y_i|x)}{\pi_{\theta_{old}}(y_i|x)}\Big)^{1/|y_i|}=\exp\Big(\tfrac1{|y_i|}\sum_t\log r_{i,t}\Big)
$$
Clip range $3\times10^{-4}$ (left) / $4\times10^{-4}$ (right) vs 0.2/0.27 for the GRPO baseline. GSPO-token variant: $s_{i,t}=\text{sg}[s_i]\cdot\pi_\theta(y_{i,t})/\text{sg}[\pi_\theta(y_{i,t})]$ allows per-token advantages. Claims: clips ~2 orders of magnitude more tokens yet trains more efficiently; stable MoE RL without Routing Replay; used for Qwen3 models.

**CISPO** — MiniMax, *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*, arXiv:2506.13585 (16 June 2025). PPO/GRPO clipping zeroes gradients of rare high-ratio "fork" tokens ("However", "Recheck", "Wait", "Aha") after the first on-policy update; DAPO's Clip-Higher was less effective with 16 off-policy updates per batch. CISPO clips the (stop-gradient) IS *weight* instead of the update, so every token keeps a gradient:
$$
\mathcal J_{\text{CISPO}}=\mathbb E\Big[\frac{1}{\sum_i|o_i|}\sum_i\sum_t\text{sg}\big(\hat r_{i,t}(\theta)\big)\hat A_{i,t}\log\pi_\theta(o_{i,t}|q,o_{i,<t})\Big],\quad\hat r_{i,t}=\text{clip}(r_{i,t},1-\epsilon^{IS}_{low},1+\epsilon^{IS}_{high})
$$
No lower bound in practice ($\epsilon_{low}$ set large); only $\epsilon_{high}$ tuned (paper gives no value; TRL defaults it to 5.0 following ScaleRL, arXiv:2510.13786). Claim: 2× speedup vs DAPO on Qwen2.5-32B zero-RL (matches DAPO with 50% of steps).

---

## 6. TRL mapping (Hugging Face TRL; checked `main` = 1.20.0.dev0 and release v1.19.0)

All in `GRPOConfig` unless noted.

| Method / knob | TRL setting | Notes (verified from source) |
|---|---|---|
| Loss aggregation | `loss_type` ∈ {`"grpo"`, `"dr_grpo"`, `"dapo"` (**default**), `"bnpo"`, `"cispo"`, `"sapo"`, `"luspo"`, `"vespo"`} | `grpo`: per-sequence mean then batch mean (help text says "not recommended due to length bias"). `bnpo`: sum / active tokens in *local* batch. `dapo`: sum / active tokens in *global* batch (accumulation-correct). `dr_grpo`: sum / (batch_size × `max_completion_length`). |
| Std normalisation | `scale_rewards` ∈ {`"group"` (default, =`True`), `"batch"`, `"none"` (=`False`)} | Docstring cites Dr. GRPO for `"none"`; `"batch"` cites "PPO Lite / Tricks or Traps" (2508.08221). |
| Dr. GRPO | `loss_type="dr_grpo"`, `scale_rewards="none"` | |
| DAPO Clip-Higher | `epsilon=0.2`, `epsilon_high=0.28` | `epsilon_high` defaults to `epsilon`; docstring cites DAPO's 0.28. |
| DAPO token-level loss | `loss_type="dapo"` | default |
| DAPO overlong filtering | `mask_truncated_completions=True` (default False) | |
| DAPO soft overlong punishment | reward fn `trl.rewards.get_soft_overlong_punishment(max_completion_len, soft_punish_cache)` | passed in `reward_funcs` |
| DAPO dynamic sampling | **not supported natively** | only the `frac_reward_zero_std` metric; implement via custom sampler/callback or verl |
| KL | `beta` (default **0.0** → no reference model loaded) | i.e., TRL defaults to DAPO/Dr. GRPO-style no-KL |
| PPO-style multiple updates | `num_iterations` (μ, default 1) | with μ=1 the ratio is 1 and clipping is inactive |
| Two-sided clipping | `delta` (default None) | caps the ratio for negative advantages |
| GSPO | `importance_sampling_level="sequence"` + `loss_type="grpo"`; tiny `epsilon` (paper 3e-4/4e-4) | TRL warns that `sequence` + `bnpo/dr_grpo/dapo/cispo` length-weights sequences; use `"grpo"` to reproduce GSPO |
| CISPO | `loss_type="cispo"` | `epsilon_high` auto-set to 5.0 |
| Multiple rewards | `reward_funcs=[...]`, `reward_weights=[...]` (default all 1.0), `multi_objective_aggregation` ∈ {`"sum_then_normalize"` (default), `"normalize_then_sum"`} | `normalize_then_sum` = GDPO: per-function group z-score (`std + 1e-4`), weighted sum, then batch z-score. ≈ MO-GRPO up to the extra batch normalisation (an affine rescale per batch). |
| Other | `top_entropy_quantile` (train only on top-ρ entropy tokens, rec. 0.2), `vllm_importance_sampling_correction=True` (default; mode `"sequence_mask"`, clip_max 3.0), `off_policy_mask_threshold`, entropy bonus options | |

**Not supported natively in `GRPOTrainer`:** DAPO dynamic sampling (filter/oversample); the exact MO-GRPO formula without the batch re-normalisation (needs a small override of advantage computation; `normalize_then_sum` is the GDPO variant); per-token dense distillation advantages mixed with outcome advantages (MiMo's $\text{sg}[\log\pi_T-\log\pi_\theta]+\alpha\hat A_{ORM}$).

**Distillation trainers.**
- **`trl.DistillationTrainer` / `DistillationConfig`** — top-level, stable, added in v1.10.0 (file absent at tag v1.9.0, present at v1.10.0; exported top-level in v1.19.0). On-policy (student generates; vLLM optional), full-vocabulary generalised JSD via `beta` (**default 1.0 = reverse KL**, 0.0 = forward KL, 0.5 = JSD), computed in chunks without materialising full logits. **Multi-teacher**: `teacher_model_name_or_path` may be a dict `{teacher_id: path}` and each dataset row's `teacher_id` column routes it to one teacher (hard routing = MOPD-style), with per-teacher metrics `teacher/{id}/jsd`. All teachers must share the student's vocabulary. It has **no outcome-reward term** ("Distillation has no reward" in source), so MiMo's $+\alpha\hat A_{ORM}$ is not supported out of the box.
- **`trl.experimental.gkd.GKDTrainer` / `GKDConfig`** — still exists in `trl.experimental` (GKD with $\lambda$, $\beta$). Other experimental distillation trainers on `main`: `gold`, `iw_opd`, `sdft`, `sdpo`, `async_distillation`, `server_distillation`, `minillm` (in v1.0 experimental; not checked whether still present).
- **PPO.** `PPOTrainer` was moved out of the top-level namespace to `trl.experimental.ppo` (present in experimental through v1.12.0) and was **removed entirely in TRL v1.13.0** (release notes: "⚠️ PPO is removed — `PPOTrainer`, `PPOConfig`, and `modeling_value_head.py` … are gone"; PR #7020; notes say `from trl import PPOTrainer` stopped working in v1.10). Users needing PPO must pin TRL ≤1.12 or use verl/OpenRLHF/NeMo RL. Top-level trainers in v1.19.0: `SFTTrainer, DPOTrainer, GRPOTrainer, AsyncGRPOTrainer, RLOOTrainer, KTOTrainer, RewardTrainer, DistillationTrainer`.

---

## 7. Recommended starting hyperparameters (synthesis; paper values where available)

- **DAPO-style reasoning RL:** `loss_type="dapo"`, `epsilon=0.2`, `epsilon_high=0.28`, `beta=0.0`, `mask_truncated_completions=True`, soft overlong punishment with cache ≈ 20–25% of max length, G=16, LR 1e-6 constant with warm-up.
- **Dr. GRPO:** `loss_type="dr_grpo"`, `scale_rewards="none"`, `beta=0.0`; keep reward scale O(1).
- **Multi-reward:** start with `multi_objective_aggregation="normalize_then_sum"`; monitor per-reward means (`rewards/{name}/mean`) for hacking of the highest-variance reward.
- **GSPO:** `importance_sampling_level="sequence"`, `loss_type="grpo"`, `epsilon≈3e-4`, `epsilon_high≈4e-4` (paper values; verify for your scale).
- **CISPO:** `loss_type="cispo"` (ε_high 5.0 default), use with several off-policy updates per batch.
- **On-policy distillation / MOPD:** `DistillationTrainer` with `beta=1.0` (reverse KL), temperature 1.0, per-row `teacher_id`; use same-lineage teachers (MOPD paper ablation).

## Sources
- DAPO: https://arxiv.org/abs/2503.14476
- Dr. GRPO: https://arxiv.org/abs/2503.20783
- MO-GRPO: https://arxiv.org/abs/2509.22047 ; https://aclanthology.org/2026.tacl-1.84/
- GDPO: https://arxiv.org/abs/2601.05242 ; Multi-objective GRPO (HydroX): https://arxiv.org/abs/2503.21819
- MiMo-V2-Flash: https://arxiv.org/abs/2601.02780 ; MOPD: https://arxiv.org/abs/2606.30406 ; NeMo RL MOPD docs: https://docs.nvidia.com/nemo/rl/latest/about/algorithms/mopd.html
- GKD: https://arxiv.org/abs/2306.13649 ; Qwen3: https://arxiv.org/abs/2505.09388 ; Thinking Machines: https://thinkingmachines.ai/blog/on-policy-distillation/
- GSPO: https://arxiv.org/abs/2507.18071 ; MiniMax-M1/CISPO: https://arxiv.org/abs/2506.13585
- TRL: https://github.com/huggingface/trl (trl/trainer/grpo_config.py, grpo_trainer.py, distillation_trainer.py, rewards/other_rewards.py; v1.13.0 release notes) ; https://huggingface.co/docs/trl/main/en/grpo_trainer
