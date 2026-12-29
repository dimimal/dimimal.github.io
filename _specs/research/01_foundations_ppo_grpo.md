# 01 — Foundations, PPO, GRPO (research notes for RL-for-LLMs notebooks)

Conventions: $q$ / $x$ = prompt, $o$ / $y$ = completion, $o_t$ = token $t$, $s_t=(q,o_{<t})$. Equations were checked against the arXiv LaTeX source, PDF text, or HTML of each paper unless marked **UNVERIFIED** or **DERIVED** (a few lines of algebra by me from verified equations).

Primary sources used: PPO [1707.06347], GAE [1506.02438], Ziegler et al. [1909.08593], InstructGPT [2203.02155], N+ details [2403.17031], Secrets of RLHF I [2307.04964], DeepSeekMath [2402.03300], DeepSeek-R1 [2501.12948, latest arXiv version, which includes the Nature-version training details], RLOO [2402.14740], REINFORCE++ [2501.03262, latest version], Tang & Munos KL pitfalls [2506.09477], Rethinking KL [2510.01555], Comedy of Estimators [2512.21852], Dr. GRPO [2503.20783], DAPO [2503.14476], Search-R1 [2503.09516], RAGEN [2504.20073], Schulman's blog http://joschu.net/blog/kl-approx.html, the 37 PPO details blog https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/, TRL docs (GRPO and SFT trainers), and the verl docs (multi-turn and agent loop).

---

## 1. LLM generation as a token-level MDP

**Formulation** (stated in RLOO 2402.14740 §2, PPO-for-RLHF background): "the initial state is determined by the prompt, each generated token is modeled as an action, and partial sequences are seen as states, with a discount factor ($\gamma\in[0,1]$) of 1 used. In this framework, only generating the `<EOS>` token carries a reward as output by the reward model which is combined with KL penalty."
- State $s_t=\{x, y_{<t}\}$; action $a_t=y_t\in\mathcal V$; policy $\pi_\theta(y_t\mid s_t)$.
- Transition: deterministic concatenation, $P(s_{t+1}\mid s_t,y_t)=1$ (RLOO §3).
- Episode: one completion, ending at EOS or the max-length cutoff. Truncation therefore matters: a cut-off completion gives a non-terminal state with no defined reward (see §6).
- Reward: sequence-level $r_\phi(x,y)$ placed on the last token. With KL shaping, every token also gets $-\beta\log\frac{\pi(y_t|s_t)}{\pi_{\rm ref}(y_t|s_t)}$ (DeepSeekMath Eq. 2; N+ Fig. 9).
- $\gamma=1$: InstructGPT App. C says "No discount is applied when estimating the generalized advantage". N+ uses $\gamma=1.0$.
- InstructGPT §3.5 describes the setup as "a bandit environment which presents a random customer prompt and expects a response … produces a reward … and ends the episode".

**Bandit view (RLOO's critique).** Because dynamics are deterministic and the reward is terminal, the problem "can be reduced to a bandit problem" with the whole completion as one action. RLOO argues that modeling partial completions is unnecessary, and its experiments favor REINFORCE/RLOO over PPO (RLOO §3–5).

**Pitfalls**
- With $\gamma=1$ and per-token KL in the reward, the return contains the sum of the per-token KL terms, so length and KL interact. DeepSeek-R1 says PPO's per-token KL reward "may implicitly penalize the length of the response" (R1 arXiv latest, Supp. A.3).
- An "episode" ending by truncation is not a terminal state. Assigning the RM score to a truncated sequence is ill-defined (§6).

---

## 2. Returns, V/Q/A, policy gradient, baselines, GAE

**Definitions** (GAE paper §2; undiscounted episodic):
$$G_t=\sum_{l\ge0}\gamma^l r_{t+l},\quad V^{\pi}(s_t)=\mathbb E[G_t\mid s_t],\quad Q^{\pi}(s_t,a_t)=\mathbb E[G_t\mid s_t,a_t],\quad A^{\pi}=Q^{\pi}-V^{\pi}.$$

**Policy gradient** (REINFORCE, Williams 1992; PG theorem, Sutton et al. 1999; general form from GAE Eq. 1):
$$g=\nabla_\theta\mathbb E\Big[\sum_t r_t\Big]=\mathbb E\Big[\sum_{t=0}^{\infty}\Psi_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big],$$
with $\Psi_t\in\{G_0,\;G_t,\;G_t-b(s_t),\;Q^\pi,\;A^\pi,\;\delta_t\}$ (GAE §2 list).

**Why a baseline is unbiased** (standard; the GAE paper's "$\gamma$-just" condition says $b_t$ may depend on anything sampled before $a_t$):
$$\mathbb E_{a\sim\pi(\cdot|s)}\big[b(s)\nabla_\theta\log\pi_\theta(a|s)\big]=b(s)\sum_a\nabla_\theta\pi_\theta(a|s)=b(s)\nabla_\theta 1=0.$$
The baseline reduces variance because $G_t-b(s_t)$ is centred. The variance-minimising $b$ is close to $V^\pi(s_t)$. **Caveat:** a baseline that depends on the action itself, or on the sample's own reward (as self-inclusive group means do at small $G$), breaks this argument. That is why RLOO uses a leave-one-out mean (§5).

**GAE** (GAE §3, verified from LaTeX):
$$\delta^V_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad \hat A_t^{\mathrm{GAE}(\gamma,\lambda)}=\sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta^V_{t+l}.$$
- $\lambda=0$: $\hat A_t=\delta_t$. Low variance, but "$\gamma$-just" only if $V=V^{\pi,\gamma}$, so biased otherwise.
- $\lambda=1$: $\hat A_t=\sum_l\gamma^l r_{t+l}-V(s_t)$. Unbiased "regardless of the accuracy of $V$", but high variance.
- Quotes: "Taking $\gamma<1$ introduces bias into the policy gradient estimate, regardless of the value function's accuracy. On the other hand, $\lambda<1$ introduces bias only when the value function is inaccurate." Also: "the best value of $\lambda$ is much lower than the best value of $\gamma$."
- Best ranges found: $\gamma\in[0.96,0.995]$, $\lambda\in[0.92,0.99]$. Conclusion: "$\lambda$ in the range $[0.9,0.99]$ usually results in the best performance" (control tasks).
- Truncated GAE as used in PPO (1707.06347 Eq. 11): $\hat A_t=\delta_t+(\gamma\lambda)\delta_{t+1}+\dots+(\gamma\lambda)^{T-t+1}\delta_{T-1}$.

**LLM specialisation (DERIVED).** Take $\gamma=\lambda=1$, a terminal reward $R$, and per-token rewards $-\beta k_{1,s}$. Then $\hat A_t=R-\beta\sum_{s\ge t}k_{1,s}-V(s_t)$, which is a Monte-Carlo return minus a learned baseline. With $\lambda<1$, credit is bootstrapped from a critic that must predict the final reward from a partial response.

**LLM evidence on $\lambda$.** DeepSeek-R1 (Supp. A.3, Fig. 4; DeepSeek-Coder-V2-Lite on MATH): "When $\lambda$ is set to 0.95 (the default value in most open-source PPO implementations), PPO performs considerably worse than GRPO. However, with careful tuning (setting $\lambda$ to 1.0), PPO's performance improves substantially, nearing that of GRPO."

**Pitfalls**
- Using the control-RL default $\lambda=0.95$ with sparse terminal rewards on long CoT causes the terminal signal to decay as $(0.95)^{T-t}$ through an inaccurate critic. That is effectively no signal 1000 tokens back (DERIVED from the GAE formula; the empirical side is R1 Fig. 4).
- $V(s_{T+1})$ must be 0 at EOS. Bootstrapping past EOS or padding is a common bug class (**UNVERIFIED** as a specific cited bug).

---

## 3. RLHF pipeline, reward model, KL regularisation, KL estimators

**Pipeline** (InstructGPT 2203.02155 §3.5): SFT → RM → PPO. The RM is a 6B model, the "value function is initialized from the RM", and a per-token KL penalty from SFT is added.

**Reward model (Bradley–Terry)** (InstructGPT Eq. 1, verified):
$$\mathrm{loss}(\theta)=-\frac{1}{\binom K2}\,\mathbb E_{(x,y_w,y_l)\sim D}\big[\log\sigma\big(r_\theta(x,y_w)-r_\theta(x,y_l)\big)\big].$$
- $K\in[4,9]$ ranked responses. All $\binom K2$ pairs from a prompt go in one batch element, because shuffling the pairs separately overfit within one epoch.
- Ziegler 1909.08593 Eq. 1 uses a 4-way softmax (choice) loss $\log\frac{e^{r(x,y_b)}}{\sum_i e^{r(x,y_i)}}$. The source writes it without a minus sign; it is maximised. The RM is normalised to mean 0 and variance 1 under $\rho$.

**RL objective** (InstructGPT Eq. 2, verified):
$$\mathrm{objective}(\phi)=\mathbb E_{(x,y)\sim D_{\pi^{\rm RL}_\phi}}\Big[r_\theta(x,y)-\beta\log\frac{\pi^{\rm RL}_\phi(y|x)}{\pi^{\rm SFT}(y|x)}\Big]+\gamma\,\mathbb E_{x\sim D_{\rm pretrain}}\big[\log\pi^{\rm RL}_\phi(x)\big].$$
- Values: $\beta=0.02$ ("optimal value is around 0.01 and 0.02"); PPO-ptx $\gamma=27.8$.
- Raising $\beta$ even to 2.0 did not fix the NLP regressions. Pretraining-mix did (App. E).

**Ziegler's adaptive $\beta$** (verified): $e_t=\mathrm{clip}\big(\frac{\mathrm{KL}(\pi_t,\rho)-\mathrm{KL}_{\rm target}}{\mathrm{KL}_{\rm target}},-0.2,0.2\big)$, $\beta_{t+1}=\beta_t(1+K_\beta e_t)$, $K_\beta=0.1$. Fixed values used: $\beta=0.1$ (CNN/DM) and $0.03$ (TL;DR). Per the paper, the KL term "plays the role of an entropy bonus".

**KL in the reward vs KL in the loss**
- *In reward (PPO/InstructGPT style):* $r_t=r_\phi(q,o_{\le t})\mathbb 1[t=T]-\beta\log\frac{\pi_\theta(o_t|q,o_{<t})}{\pi_{\rm ref}(o_t|q,o_{<t})}$ (DeepSeekMath Eq. 2). This is $k_1$ per token, treated as a reward (no gradient through it), so it enters the advantages via GAE.
- *In loss (GRPO):* "instead of adding KL penalty in the reward, GRPO regularizes by directly adding the KL divergence … to the loss, avoiding complicating the calculation of $\hat A_{i,t}$" (DeepSeekMath §4.1.1).

**Schulman's estimators** (blog, verified). Samples $x\sim q$, ratio $r=p(x)/q(x)$, target $\mathrm{KL}[q,p]$:
$$k_1=-\log r,\qquad k_2=\tfrac12(\log r)^2,\qquad k_3=(r-1)-\log r .$$
- $k_1$: unbiased, high variance (negative on about half the samples).
- $k_2$: biased, but its expectation is an f-divergence that matches KL to second order.
- $k_3$: unbiased and always $\ge0$ (Bregman-style control variate, $\lambda=1$).
- Blog table, $q=N(0,1)$, $p=N(0.1,1)$, true KL 0.005, as bias/true and std/true: k1 0/20; k2 0.002/1.42; k3 0/1.42.
- Blog table, $p=N(1,1)$, true KL 0.5: k1 0/2; k2 0.25/1.73; k3 0/1.7.
- Mapping to GRPO: $q=\pi_\theta$, $p=\pi_{\rm ref}$, so DeepSeekMath Eq. 4 is exactly $k_3$:
$$\mathbb D_{KL}[\pi_\theta\|\pi_{ref}]=\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})}-\log\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})}-1 .$$

**Gradient bias of KL-as-loss** (Tang & Munos 2506.09477, verified from HTML). Their names: "vanilla" is $k_1$, "squared" is $k_2$, "variance reduced" is $k_3$. With on-policy samples $y\sim\pi$:
- $\mathbb E[\nabla k_1]=\mathbb E[\nabla\log\pi]=0$. As a loss, $k_1$ does nothing in expectation.
- $\mathbb E[\nabla k_3]=\nabla\mathrm{KL}(\pi_{\rm ref}\,\|\,\pi)\neq\nabla\mathrm{KL}(\pi\,\|\,\pi_{\rm ref})$. It is the gradient of the *other* KL direction, so the combined objective converges to a different policy.
- $\mathbb E[\nabla k_2]=\mathbb E_\pi[\log\frac{\pi}{\pi_{\rm ref}}\nabla\log\pi]=\nabla\mathrm{KL}(\pi\,\|\,\pi_{\rm ref})$. The estimator is biased as a *value* but gives the correct gradient.
- *Sequential pitfall:* summing per-token KL losses "only produce[s] a partial derivative at best to the full sequence-level KL", because it ignores how token $t$ affects future tokens' KL. The correct "cumulative" estimator is $\sum_t\big(\sum_{s\ge t}\log\rho_s\big)\nabla\log\pi(y_t|y_{<t})$.
- The paper names TRL, Open Instruct, and GRPO's pseudocode as affected. Effects are largest at high KL (e.g. on-policy distillation) and small at low KL.
- 2510.01555 reaches the same conclusions: $k_1$-in-reward is the principled reverse-KL gradient; $k_2$-as-loss is gradient-equivalent on-policy; "$k_3$-as-loss (as in GRPO) is a first-order, biased approximation". Off-policy $k_n$-as-loss also needs an importance-sampling correction.
- 2512.21852 reports empirically (Qwen2.5-7B, Llama-3.1-8B-Instruct, Qwen3-4B) that biased-gradient configurations cause instability, and unbiased ones do better in and out of domain.
- **DERIVED teaching point:** $k_1$-in-reward with $\gamma=\lambda=1$ returns gives a token-$t$ coefficient of $-\beta\sum_{s\ge t}k_{1,s}$. That is exactly Tang & Munos' cumulative estimator. So classic PPO-RLHF with $\lambda=1$ gets the right sequence-level KL gradient, while GRPO's per-token $k_3$ loss does not.
- TRL docs list `use_bias_correction_kl` (default True): it multiplies $k_3$ by the per-token importance ratio "so that the KL gradient becomes the unbiased reverse-KL gradient, as described in the DeepSeek-V3.2 paper [2512.02556]". DeepSeek-V3.2 itself was **UNVERIFIED** (not read).

**Pitfalls**
- A sign bug flips the reward *and* the KL together. Ziegler 1909.08593 §"Bugs can optimize for bad behavior": a sign flip produced maximally negative-sentiment yet fluent text.
- $k_2$ looks like "just a biased estimator" but is the gradient-correct choice. $k_3$ looks unbiased but gives the wrong gradient.
- "KL" in different papers means different directions and placements. Always state the sampling distribution, the placement (reward or loss), and whether gradients flow through the term.

---

## 4. PPO and its LLM adaptation

**Objectives** (1707.06347, verified from PDF):
$$\rho_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\rm old}}(a_t|s_t)},\qquad L^{CLIP}(\theta)=\hat{\mathbb E}_t\big[\min(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)\big]\ \ (7)$$
$$L^{CLIP+VF+S}_t(\theta)=\hat{\mathbb E}_t\big[L^{CLIP}_t(\theta)-c_1L^{VF}_t(\theta)+c_2S[\pi_\theta](s_t)\big],\quad L^{VF}_t=(V_\theta(s_t)-V_t^{\rm targ})^2\ \ (9)$$
- Value clipping (not in the paper; it comes from the baselines code, documented in the 37-details blog): $L^V=\max\big[(V_{\theta_t}-V_{\rm targ})^2,\ (\mathrm{clip}(V_{\theta_t},V_{\theta_{t-1}}-\epsilon,V_{\theta_{t-1}}+\epsilon)-V_{\rm targ})^2\big]$, with $V_{\rm targ}=\hat A+V_{\rm old}$.
- Evidence on value clipping: Engstrom et al. (2005.12729) found "no evidence that the value function loss clipping helps"; Andrychowicz et al. (2006.05990) suggest it "even hurts".
- Original hyperparameters, Mujoco: $T=2048$, Adam 3e-4, 10 epochs, minibatch 64, $\gamma=0.99$, $\lambda=0.95$.
- Original hyperparameters, Atari: $\epsilon=0.1\cdot\alpha$, $c_1=1$, $c_2=0.01$, 3 epochs.
- Clip ablation: $\epsilon=0.2$ was best (0.82, vs 0.76 at 0.1 and 0.70 at 0.3).

**LLM-specific PPO**
- *Four models:* actor (trained), critic (trained), reward model (frozen), reference (frozen). InstructGPT: 6B RM and 6B value function shared across policy sizes. The 175B RM was rejected partly because it was "unstable … less suitable … as initializations for the PPO value functions".
- *Critic init from the RM:* InstructGPT and N+ Detail 22 ("warm-starting … can greatly improve initial gradients"; "trained value model looks like a per-token RM").
  - **Counter-evidence:** Secrets of RLHF §5.3.3 found "The initialization of the critic model did not significantly affect the convergence or fluctuation of the PPO and only varied the numerical stability at the early stage". A policy *without* SFT, however, "is clearly incapable".
- *Per-token reward:* RM score at EOS plus per-token KL elsewhere (N+ Fig. 9, example: 4.50 at EOS, small negatives elsewhere).
- *Token-level GAE* with $\gamma=1$, $\lambda=0.95$ (N+). InstructGPT: no discount; $\lambda$ not stated in the source excerpt I read (**UNVERIFIED**).
- *Advantage whitening:* `whiten(advantages)` with mean shifted back (N+ Detail 25). Per-minibatch in classic PPO (37-details blog).
- *Reward whitening* (optional, N+ Detail 24) produced shorter outputs and a lower raw preference, but similar results once controlled for length.
- *EOS trick* (N+ Detail 23): completions without EOS get a constant reward of −1, because "Without an EOS token, the completion's reward is undefined."
- *Dropout off* everywhere (N+ Detail 7). Otherwise logprobs are not reproducible and the ratio is ≠1 in the first epoch.
- *Padding:* left-pad queries for generation and right-pad for the RM. The RM score is read at "first padding index minus 1" (Details 5, 12, 14).

**Hyperparameter ranges seen**

| | InstructGPT | N+ (TL;DR, Pythia 1–6.9B) | Secrets (PPO-max) |
|---|---|---|---|
| β (KL) | 0.02 | 0.05 | 0.05 in KL experiments; Anthropic baseline cited 0.001 |
| clip ε | 0.2 | 0.2 (value clip 0.2) | — |
| γ / λ | 1 / ? | 1.0 / 0.95 | — |
| epochs × minibatches | 1 inner epoch, 512 batch / 64 mb | 4 epochs, 1 mb, batch 512 | buffer small |
| lr | policy diverged >8.05e-6 w/o ptx; VF lr 9e-6 | 3e-6 AdamW eps 1e-5 | policy 5e-7, critic 1.65e-6 |
| temp | 1.0 | 0.7 | — |
| c₁ | — | 0.1 | clipped value loss |

**Secrets of RLHF (2307.04964) PPO-max** (from LaTeX): reward normalisation and clipping with historical statistics,
$$\tilde r(x,y)=\mathrm{clip}\Big(\frac{r_n(x,y)-\overline{r(x,y)}}{\sigma(r(x,y))},-\delta,\delta\Big);$$
token-level KL penalty $r_{\rm total}=r-\eta\,\mathrm{KL}$; critic initialised from the RM and pre-trained; global gradient clipping; small experience buffer; pretraining LM loss; clipped value loss. They monitor **perplexity, response length and KL** rather than reward. "Pattern collapse" means rising reward from RM exploitation, with longer and lower-perplexity outputs. They recommend a KL penalty over an entropy bonus.

**Pros:** dense per-token credit assignment (in principle); a well-understood trust region; works with a learned RM; the KL-in-reward route gives correct sequence-KL gradients.

**Cons:**
- Memory and compute for 4 models, 2 of them trained with Adam states.
- The critic must predict final reward from a prefix. DeepSeekMath: "usually only the last token is assigned a reward score … may complicate the training of a value function that is accurate at each token". R1: "even less feasible" with reflective long CoT.
- Sensitive to many knobs (λ, β, lr, whitening). RLOO finds it outperformed by REINFORCE/RLOO in RLHF.

**Pitfalls**
- λ=0.95 default on long sparse-reward tasks (R1).
- EOS == PAD token, which masks EOS out of SFT so the model never learns to stop (N+ Detail 3).
- Dropout on.
- Reward read at the wrong index under left padding.
- Reward and KL scales drifting. Use whitening or normalisation.
- Monitoring only reward.
- Value clipping thresholds not matched to the reward scale (**UNVERIFIED** as a cited finding).

---

## 5. GRPO (and critic-free relatives)

**GRPO objective** (DeepSeekMath 2402.03300 Eq. 3, verified from PDF/HTML):
$$\mathcal J_{GRPO}(\theta)=\mathbb E_{q\sim P(Q),\{o_i\}_{i=1}^G\sim\pi_{\theta_{old}}(O|q)}\Bigg[\frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\Big[\rho_{i,t}\hat A_{i,t},\ \mathrm{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_{i,t}\Big]-\beta\,\mathbb D_{KL}[\pi_\theta\|\pi_{ref}]\Big\}\Bigg]$$
with $\rho_{i,t}=\frac{\pi_\theta(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})}$ and $\mathbb D_{KL}$ = $k_3$ (Eq. 4).
- **Outcome supervision:** $\hat A_{i,t}=\tilde r_i=\frac{r_i-\mathrm{mean}(\mathbf r)}{\mathrm{std}(\mathbf r)}$ for all $t$.
- **Process supervision:** $\hat A_{i,t}=\sum_{\mathrm{index}(j)\ge t}\tilde r_i^{\mathrm{index}(j)}$, with step rewards normalised over the whole group.
- DeepSeekMath hyperparameters: policy lr 1e-6; β=0.04; **G=64**; max length 1024; batch 1024; "a single update following each exploration stage".
- Iterative GRPO: the reference model is reset to the policy each iteration, and the RM is continually trained with 10% replay (Alg. 1).
- No critic: "uses the average reward of multiple sampled outputs … as the baseline".

**DeepSeek-R1 (2501.12948, latest arXiv version)**
- The objective (Eq. 1/11) is *written at sequence level*: $\mathrm{clip}\big(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)},1-\varepsilon,1+\varepsilon\big)A_i$. There is no $1/|o_i|$; KL is $k_3$ on $\pi(o_i|q)$; $A_i=\frac{r_i-\mathrm{mean}(\{r\})}{\mathrm{std}(\{r\})}$.
  - Whether the implementation is token-level is **UNVERIFIED**. The notation differs from DeepSeekMath, so do not treat R1 as defining a sequence-ratio algorithm.
- R1-Zero training: lr 3e-6; β=0.001; temperature 1; **G=16**; max length 32,768, raised to 65,536 after step 8.2k; 32 questions/step (batch 512); 10,400 steps.
- The reference model is replaced by the latest policy every 400 steps.
- 8,192 outputs per rollout, "randomly split into 16 mini-batches and trained for only a single inner epoch". So minibatches 2–16 are off-policy and the clipping is active.
- First RL stage of R1 (§3.2.1): "the GRPO clip ratio ε to 10". This is surprising, far from 0.2, and is reported as written. The paper says a low value "can lead to the truncation of gradients for a significant number of tokens".
- Rule-based rewards (accuracy plus format) for R1-Zero, because "the neural reward model may suffer from reward hacking". Later stages do use RMs.

**Pros:**
- No critic, so one fewer trained model and no value-learning failure modes.
- The group baseline matches comparative RMs (DeepSeekMath).
- Simple. R1 Fig. 4: matches λ-tuned PPO without tuning.

**Cons and failure modes**
1. **Length bias from $1/|o_i|$** (Dr. GRPO 2503.20783): for $\hat A>0$, short responses get larger per-token updates; for $\hat A<0$, "longer responses are penalized less". Result: long wrong answers grow. They report that trl, OpenRLHF, verl, SimpleRL-Zero and Open-Reasoner-Zero all use per-response `masked_mean`.
   - Fix (Dr. GRPO): drop $1/|o_i|$ and normalise by a constant (the generation budget).
   - Fix (DAPO 2503.14476 Eq. 12): token-level $\frac{1}{\sum_i|o_i|}\sum_i\sum_t$.
2. **Difficulty bias from std**: groups with low std (nearly all right or all wrong) get up-weighted. Dr. GRPO uses $\tilde A_i=R_i-\mathrm{mean}(\mathbf R)$.
3. **Zero-signal groups**: all-correct or all-wrong groups give $\hat A\equiv0$, which shrinks the effective batch. DAPO dynamic sampling enforces $0<|\{o_i\ \text{correct}\}|<G$. RAGEN StarPO-S keeps the top 25% of prompts by reward std.
4. **$k_3$-as-loss gradient bias** and per-token partial KL gradient (§3). Many recipes now set β=0: DAPO ("this restriction is not necessary"), TRL default `beta=0.0`, RAGEN StarPO-S.
5. **Entropy collapse**: DAPO clip-higher ($\varepsilon_{low}=0.2$, $\varepsilon_{high}=0.28$). RAGEN "Echo Trap" shows reward-variance collapse, entropy drop, and gradient spikes.
6. **Truncation noise**: DAPO overlong filtering masks the loss on truncated samples, and soft overlong punishment adds $R_{\rm length}$. DAPO settings: $L_{max}=16384$, $L_{cache}=4096$, G=16, lr 1e-6, prompt batch 512.
7. With μ=1 and a single minibatch, $\rho\equiv1$. Clipping is then a no-op and GRPO reduces to REINFORCE with a group baseline (DERIVED). Clipping only matters with multiple minibatches or epochs.
8. Std ≈ 0 gives a division blow-up. Implementations add a small ε; the exact value is **UNVERIFIED** per framework.

**Typical ranges:**
- G: 8–64 (DeepSeekMath 64; R1 and DAPO 16).
- β: 0–0.04 (0.04 DeepSeekMath, 0.001 R1, 0 DAPO/TRL default).
- lr: 1e-6 to 3e-6.
- ε: 0.2 (DAPO high 0.28; R1 stage-1 states 10).
- TRL defaults: `loss_type="dapo"`, `scale_rewards="group"`, `epsilon=0.2`, lr 1e-6.

**RLOO** (2402.14740). Treats the full completion as one action, with KL-shaped sequence reward $R(x,y)=r(x,y)-\beta\log\frac{\pi(y|x)}{\pi_{ref}(y|x)}$ and
$$\frac1k\sum_{i=1}^k\Big[R(y_{(i)},x)-\frac1{k-1}\sum_{j\ne i}R(y_{(j)},x)\Big]\nabla\log\pi(y_{(i)}|x),\quad y_{(1..k)}\overset{iid}{\sim}\pi_\theta(\cdot|x).$$
The leave-one-out baseline is independent of $y_{(i)}$, so the estimator is exactly unbiased. **DERIVED:** $R_i-\frac{1}{k-1}\sum_{j\ne i}R_j=\frac{k}{k-1}(R_i-\bar R)$. So GRPO without std normalisation is RLOO up to the scale $k/(k-1)$ and the loss aggregation. RLOO beats PPO, DPO and RAFT in their setup, and RLOO$_{k=2}$ ≈ RAFT$_{k=4}$. Its thesis is that the strong pretrained initialisation makes REINFORCE's variance tolerable, so a critic's bias isn't worth it.

**REINFORCE++** (2501.03262, latest version). The PPO-clipped objective with no critic. Advantage $A_{q,o_t}=r(o_{1:T},q)-\beta\sum_{i=t}^T\mathrm{KL}(i)$, with $k_1$ per-token KL in the return, which is the cumulative estimator. The main idea is **global batch advantage normalisation**, $(A-\mathrm{mean}_{batch})/(\mathrm{std}_{batch}+\epsilon)$, instead of per-group std, which they call "biased local normalization". The $k>1$ variant ("REINFORCE++-baseline") subtracts the group mean, then normalises with batch statistics, and uses a separate $k_2$ KL loss, citing $k_3$ as "an unstable approximation". The paper presents it as PPO with critic removed, $\gamma=\lambda=1$, and batch normalisation as the baseline. Note: earlier arXiv versions framed the method differently. Pin a version when citing.

---

## 6. Loss masking

**What is masked.** Only policy-generated tokens enter the ratio, the advantage-weighted loss, the KL term, *and the normaliser*. Prompt, system, user, tool or observation, and padding tokens stay in the attention context but get mask 0.

**Sources stating this explicitly**
- **TRL SFT:** `assistant_only_loss=True` "ensures that loss is computed **only** on the assistant responses, ignoring user or system messages". It requires `{% generation %}`/`{% endgeneration %}` in the chat template; TRL auto-patches known families such as Qwen3. `completion_only_loss` defaults to completion-only for prompt-completion datasets. Padding uses ignore index −100.
- **TRL GRPO:** the loss sums over completion tokens $t=1..|o_i|$ only. The docs do not explicitly describe masking of tool-result tokens in the loss; they say only that length metrics count "only non-tool tokens" (**UNVERIFIED** for loss).
- **verl agent loop:** `response_ids` = "Response token ids including LLM generated token, tool response token"; `response_mask` = "1 for LLM generated token, 0 for tool response token".
- **verl multi-turn (SGLang):** "only tokens generated by the assistant are included in the loss mask". Uses delta-based tokenization between the template renderings of `messages[:i]` and `messages[:i+1]`, with a boundary sanity check (`strict` by default).
- **Search-R1 (2503.09516):** $I(y_t)=1$ for LLM tokens and 0 for retrieved tokens, applied in the sum *and* the normaliser $\frac{1}{\sum_t I(y_t)}\sum_{t:I(y_t)=1}$, and also in the KL. Ablation, Qwen2.5-7B PPO: average EM 0.431 with masking vs 0.343 without.
- **RAGEN (2504.20073):** the main text does *not* explicitly specify observation masking. Its PPO/GRPO equations sum over all trajectory tokens, and the main text says components "will be jointly optimized". The appendix ablates an undefined "response masking". Cite Search-R1 and verl for explicit statements instead.
- **SkyRL:** only a WIP docs PR describing `loss_mask` built from message roles was found (**UNVERIFIED**).

**Pitfalls**
1. **Normaliser must count only unmasked tokens.** Otherwise observation or pad tokens dilute the loss and introduce a length/observation-size bias. Aggregation across devices and gradient accumulation also matters: TRL `bnpo` normalises over the local batch and `dapo` over the global accumulated batch.
2. **Retokenization drift** (verl agent loop): re-tokenizing final chat messages "may not equal" the concatenated per-turn ids, because the tool parser alters content and decode→encode is not round-trip safe. This is "critical to RL training" because logprobs no longer correspond to sampled tokens. Use token-in-token-out.
3. **Chat templates that rewrite history:** "Qwen3 series will remove all reasoning content before the last user message", and QwQ-32B has a known template bug. As a result, training sees `<think>` content that inference context did not, or the reverse (verl docs).
4. **EOS handling:** do not set PAD=EOS, or EOS gets masked and the model never learns to stop (N+). The EOS token *must* be inside the loss mask. The RM score position is computed from the first pad index. If PAD==EOS, that index logic breaks (DERIVED).
5. **Truncated completions:** they have no EOS and an undefined RM score. Options are the EOS trick (−1, N+/Ziegler), mask entirely (DAPO overlong filtering; TRL `mask_truncated_completions`: "excluded from the loss calculation, preventing them from being incorrectly penalized"), or soft length penalty (DAPO).
6. **Left vs right padding:** generation needs left padding and RM/SFT right padding, so attention masks and position ids must be adjusted. N+ measured only −0.000544 average reward difference, but a wrong index is catastrophic (Detail 14).
7. **Rollout-vs-trainer logprob mismatch** (vLLM vs FSDP) appears as $\rho\ne1$ on-policy. TRL applies IS correction by default (`vllm_importance_sampling_correction=True`, sequence_mask mode, cap 3.0). Generation-side `repetition_penalty` or `top_p` corrupt the IS ratios unless handled.
8. **Template turn-boundary tokens** (`<|im_end|>`, `<|im_start|>assistant`) need a deliberate decision: the end-of-turn token generated by the model should be trained, while the role header inserted by the template should not. verl's boundary check is meant to catch mistakes here (**UNVERIFIED** as a cited rule; consistent with verl's description).

---

## Corrections to common beliefs (summary)
- GRPO's $k_3$ is unbiased as a *value* but its gradient, used as a loss, is the gradient of $\mathrm{KL}(\pi_{ref}\|\pi)$. $k_2$, the "biased" one, gives the correct $\nabla\mathrm{KL}(\pi\|\pi_{ref})$ (2506.09477, 2510.01555).
- The per-sequence $1/|o_i|$ in GRPO, and the `masked_mean` in most PPO repos, induce a length bias (2503.20783).
- R1 writes GRPO with *sequence-level* ratios. It resets the reference every 400 steps, uses β=0.001, G=16, and states a stage-1 clip ratio of 10.
- PPO with GAE λ=1 nearly matches GRPO on MATH; the common λ=0.95 default is the problem (R1 Supp. A.3).
- Critic initialisation from the RM mattered little in Secrets of RLHF; SFT initialisation of the policy mattered a lot.
- RAGEN does not explicitly document observation-token masking. Search-R1 and verl do.
