# 03 — Systems (sync vs async), Training Diagnostics, Reward Design for LLM RL

Research notes for the notebook series. Compiled 2026-12-07. Every claim carries a source. **UNVERIFIED** means I could not confirm it against the primary text, usually because the source page would not load or I only saw a secondary summary. Config-key names change quickly in verl, TRL and prime-rl, so pin a version before copying any of them.

---

## Part 1 — Synchronous vs asynchronous RL systems

### 1.1 The colocated synchronous loop

The canonical loop is **generate → score → (ref/old log-prob forward) → train → sync weights**. Rollout (vLLM/SGLang) and training (FSDP/Megatron) usually share the same GPUs ("colocated" or "hybrid engine"), and the loop alternates between phases.
- **Pros:** strictly on-policy apart from numerics, simple to reason about, and one copy of the GPUs.
- **Cons:** the generation phase is gated by the *longest* response in the batch. GPUs sit idle while long-tail sequences finish. AReaL's motivation is exactly that sync systems idle GPUs "waiting for the longest output" (arXiv 2505.24298).
- slime switches colocated/decoupled with a single `--colocate` flag, and switches sync/async by moving a `ray.get` call (LMSYS blog, https://lmsys.org/blog/2025-07-09-slime).

### 1.2 Disaggregated / asynchronous designs

| System | Design | Off-policy handling | Reported speed-up |
|---|---|---|---|
| **Asynchronous RLHF** (Noukhovitch et al., arXiv 2410.18252) | Generation and learning are separated. Training uses samples that are one or more steps old. | Studied which algorithms tolerate off-policy data: **online DPO is the most robust**, and robustness grows with policy size. | ~40% faster on LLaMA-3.1-8B instruction following, ~70% faster on Rho-1B GSM8k, matching final performance. |
| **AReaL** (arXiv 2505.24298) | Fully async. Rollout workers never wait. Rollouts are **interruptible**: on `update_weights`, the worker discards the KV cache computed under the old weights, recomputes it and continues, so one trajectory can span several policy versions. | **Decoupled PPO**: behaviour policy π_behav vs proximal policy π_prox (= params before the current update, i.e. recomputed old log-probs). Objective: E[(π_prox/π_behav)·min(u·Â, clip(u,1±ε)·Â)], with u = π_θ/π_prox. Max staleness **η** is enforced by rate-limiting generation: ⌊(N_r−1)/B⌋ ≤ i+η. Defaults are η=4 (code) and η=8 (math). | Up to **2.77×** (1.5B math: 41.0h → 14.8h). About 2.27× at 7B, 2.23× at 14B, 1.64× at 32B. Interruptible generation adds +12–17% throughput, and dynamic token-budget micro-batching adds about +30%. |
| **PipelineRL** (Piché et al., arXiv 2509.19128) | **In-flight weight updates**: vLLM pauses briefly between decode steps, receives new weights and continues. The stale KV cache is *kept*, not recomputed. | Truncated-IS REINFORCE, min(c, π/μ) with c=5. On-policyness is monitored with normalized **ESS** = (Σw)²/(N·Σw²). Max lag ≈ ⌈t_gen/t_train⌉. Stale-KV sequences were "only slightly more divergent" than recomputed ones. | ~**2×** faster to the same reward than conventional RL with G=32 optimizer steps per RL step, on 128 H100s. Conventional G=64 diverged. The advantage shrinks when generation lengths are uniform or compute is scarce. |
| **LlamaRL** (Meta, arXiv 2505.24034) | Single-controller PyTorch. Generator and trainer can use different model-parallel sizes and precision (fp8 generator, bf16 trainer). Weight sync uses device-direct memory access. | **AIPO**: one-sided truncated IS, min(π/μ, ρ)·A·∇log π, with A = r − mean of n samples. ρ ∈ [2,10] "works generally well". | 2.52× (8B), 3.98× (70B), **10.7×** (405B) per-step speed-up vs a DeepSpeed-Chat-like baseline. Most of the 405B gain comes from flexible parallelism, not fp8. |
| **INTELLECT-2 / prime-rl** (arXiv 2505.07291) | Globally distributed, permissionless inference workers. **TOPLOC** verifies untrusted rollouts. **SHARDCAST** broadcasts weights (62 GB in about 14 min). | Main run used **2-step asynchrony**. Ablations with up to 4 steps matched sync. Two-sided GRPO clipping with δ=4 (ε=0.2), and gradient clipping at 0.1. | Step timings only (about 22 min per train step). |
| **prime-rl (current)** | Disjoint trainer and inference GPUs. INTELLECT-3 (arXiv 2512.16144) describes it as one-step off-policy. | Docs: `max_async_level` defaults to 2 (https://docs.primeintellect.ai/prime-rl/async). **UNVERIFIED:** an Apr-2026 PR reportedly replaces this with `max_off_policy_steps`, which drops rollouts past that age. | — |
| **slime** (THUDM; https://github.com/THUDM/slime) | Megatron trainer + SGLang rollout + a Data Buffer. Used for GLM-4.5 through GLM-5.x. The `fully_async` path targets long-tail agentic rollouts. An `/abort_request` endpoint supports partial rollouts. | — | No numbers are published on the blog. |
| **verl** | `one_step_off_policy` and `fully_async_policy` now live in **verl-recipe**, pinned to v0.9.1. Mainline async is the "V1 async trainer" (https://verl.readthedocs.io/en/latest/advance/one_step_off.html). The fully-async recipe has Rollouter, MessageQueue, Trainer and ParameterSynchronizer components, and knobs `staleness_threshold` and `trigger_parameter_sync_step` plus partial rollout (nano-verl mirror docs). | Rollout Correction module (see 1.3). | One-step-overlap: 18h21m → 13h06m in an older benchmark table (secondary; **UNVERIFIED** in the current docs). |
| **Magistral** (Mistral, arXiv 2506.10910) | Generators run continuously. Weights are pushed over NCCL mid-generation and "we do not refresh the cache". Weight update takes under 5 s. | A bounded queue limits off-policyness. Performance degraded when a batch contained more than 2 minibatch updates. | Greedy packing cut padding by 19%. |
| **ScaleRL** (Meta, arXiv 2510.13786) | Compared PPO-off-policy-k with PipelineRL-k. | Both reach a similar **asymptote**, but PipelineRL is substantially more **compute-efficient**. k=8 was best. | — |

### 1.3 How staleness affects stability

- **AReaL ablation** (1.5B math, AIME24, without → with decoupled objective): η=0: 42.0. η=1: 41.8/42.1. η=2: 40.0/41.8. η=4: **23.3**/42.2. η=8: 35.7/41.0. η=16: 35.8/38.7. η=∞: 34.0/36.9. The pattern is that naive PPO degrades sharply even at small staleness, because the clip is centred on the wrong policy. With the decoupled objective, η≤8 is roughly free, but unbounded staleness still costs about 5 points (arXiv 2505.24298).
- **Skywork-OR1** (arXiv 2505.22312): more SGD steps per rollout batch (N_SGD = 2 or 4, i.e. off-policy reuse) made entropy collapse within a few steps and lowered test performance. A larger rollout batch did *not* fix it.
- **Magistral:** at most 2 minibatch updates per batch (arXiv 2506.10910).
- **INTELLECT-2:** async up to 4 steps matched sync. Gradient norm growth and a rising clip ratio preceded collapse (arXiv 2505.07291).

### 1.4 Training–inference mismatch (the "secret off-policy" problem)

- **Problem.** Even with identical weights, the inference engine (vLLM/SGLang kernels, possibly fp8/int8) and the trainer (FSDP/Megatron) produce different token probabilities, so "on-policy" RL is actually off-policy. For some tokens, vLLM assigns probability ≈1 where FSDP assigns ≈0. Source: Yao, Liu, Zhang, Dong, Shang, Gao, *"Your Efficient RL Framework Secretly Brings You Off-Policy RL Training"*, blog of Aug 5 2025 (https://fengyao.notion.site/off-policy-rl), also published as *"On the Rollout-Training Mismatch in Modern RL Systems"* (NeurIPS 2025 OPT workshop). Code: https://github.com/yaof20/Flash-RL (int8/fp8 rollouts with TIS, recommended for models of 14B and up).
- **TIS (truncated IS).** Weight each token's policy-gradient term by min(π_train/π_infer, C). It is one-sided: large ratios are capped and small ones pass through. This trades a little bias for bounded variance (Lambert RLHF book, arXiv 2504.12501). **UNVERIFIED:** the blog's own C value. verl's default threshold is 2.0, with 1.5–5 typical at token level and 2–10 at sequence level (verl Rollout Correction docs).
- **MIS (masked IS).** Zero the token or sequence when the ratio falls outside the bound, rather than capping it. Introduced in *"When Speed Kills Stability"* (yingru.notion.site; **UNVERIFIED**: content and authorship, since the page would not load).
- **IcePop** (Ring-1T, arXiv 2510.18855 §2.3.2). Mask with M(k)=k if α≤k≤β else 0, applied to π_train(θ_old)/π_infer(θ_old) inside a GRPO objective, with **α=0.5, β=5**. A narrow range of [0.5, 2] destabilized training. The authors argue that TIS's residual updates on outlier tokens compound, which matters especially in MoE models where the mismatch grows over training. The clipped fraction is about 1–2‰ of tokens, rising with training, and clipped tokens have higher entropy.
- **MoE routing.** Router inconsistency is a major source of mismatch. Rollout Routing Replay (R3) replays the inference routes during training (arXiv 2510.11370).
- **Precision fixes.** Use **FP16 instead of BF16** for both engines: the mismatch "virtually eliminated", and BF16 sequence-level mismatch grows much faster with length (Qi et al., arXiv 2510.26788; verl supports FP16 for FSDP/Megatron dense models). ScaleRL found that an **FP32 LM head** raised the asymptote from 0.52 to 0.61 (arXiv 2510.13786).
- **Framework support:**
  - **verl** `algorithm.rollout_correction`: `rollout_is ∈ {token, sequence}`, `rollout_is_threshold` (a float gives TIS, a "lo_hi" string gives IcePop-style masking), `rollout_rs` (rejection sampling with k1/k2/k3 at token, seq-sum, seq-mean or seq-max level), and `bypass_mode` (sets π_old = π_rollout, skipping a forward pass). In decoupled mode it is a **three-policy** setup (rollout, old/proximal, current), which is AReaL's decoupled PPO.
  - **TRL** `vllm_importance_sampling_correction=True` (default), `vllm_importance_sampling_mode` (default `"sequence_mask"`, with `*_truncate` = TIS and `*_mask` = MIS), and `clip_max=3.0`.
  - **OpenRLHF** logs `vllm_kl` and `is_filter_ratio`.
  - **ms-swift** additionally supports DeepSeek-V3.2 "off-policy sequence masking": mask sequence i if its mean log π_old − log π_θ exceeds δ **and** Â_i<0.
- **Caveat** (**UNVERIFIED**, secondary search snippet): one report found that sequence-level IS masking pruned many low-entropy responses and could itself drive entropy collapse.

### 1.5 Practical optimisation knobs

| Knob | Effect | Guidance (source) |
|---|---|---|
| Max staleness (η / async level / `staleness_threshold`) | Throughput vs bias/variance | η≤4–8 is fine *with* decoupled/IS correction (AReaL). k=8 for PipelineRL (ScaleRL). Async-2 for INTELLECT-2. verl fully-async recommends `staleness_threshold` < 1. |
| Minibatch updates per rollout batch (PPO epochs × minibatches) | More reuse means more off-policy | ≤2 (Magistral). N_SGD>1 accelerates entropy collapse (Skywork-OR1). |
| Generation batch size (PipelineRL H) | Larger H means more lag and latency | Use the smallest H that keeps the trainer fed (arXiv 2509.19128). |
| Partial rollouts | Kill the straggler tail and resume next iteration | Kimi k1.5 uses a fixed token budget per rollout, with unfinished parts carried to the next iteration (arXiv 2501.12599). APRIL over-provisions requests and stops once enough finish: +22.5% average throughput, integrated in slime (arXiv 2509.18521). AReaL's interruptible generation gives +12–17%. |
| Sequence packing / dynamic batching | Removes padding and balances tokens across ranks | AReaL token-budget micro-batches: about +30%. Magistral greedy packing: −19% padding. OpenRLHF `dynamic_batch_enable` with seq-len-balanced partitions. |
| Length control | Truncated samples are long-tail and noisy | DAPO overlong filtering plus soft punishment. ScaleRL interruption (forced end-of-thinking). |
| Zero-variance filtering / dynamic sampling | Avoids wasted compute on zero-advantage groups | DAPO dynamic sampling. Magistral and ScaleRL filter zero-advantage groups. |
| Precision | Mismatch | FP16, or FP32 LM head, plus TIS/MIS/IcePop. |

---

## Part 2 — Diagnostics: what to log and how to read it

### 2.1 Metric names by framework

| Concept | verl (ascend dev-guide metrics table; `metric_utils.py`) | TRL `GRPOTrainer` (docs) | OpenRLHF (source, `ppo_actor.py` / `experience_maker.py`) |
|---|---|---|---|
| Reward | `critic/score/{mean,max,min}` (raw verifier score), `critic/rewards/*` (after KL-in-reward) | `reward`, `reward_std`, `rewards/{func}/mean`, `rewards/{func}/std` | `reward`, `return`, `group_reward_std` |
| Zero-std groups | — (DAPO dynamic sampling filters them) | `frac_reward_zero_std` | — |
| Length / truncation | `response_length/{mean,max,min,clip_ratio}`, `response_length_non_aborted/*`, `response/aborted_ratio`, `prompt_length/clip_ratio` | `completions/{mean,min,max}_length`, `completions/mean_terminated_length`, `completions/clipped_ratio` | `response_length`, `total_length` |
| Entropy | `actor/entropy` (needs `calculate_entropy=True` or entropy_coeff≠0) | `entropy` | `entropy_loss` (if entropy_coef is set) |
| KL to reference | `actor/kl_loss`, `actor/kl_coef`, `actor/reward_kl_penalty(_coeff)` | `kl` (only if β≠0) | `kl`, `logprobs_diff` |
| PPO clip | `actor/pg_clipfrac`, `actor/pg_clipfrac_lower` (dual-clip, Â<0, `clip_ratio_c`=3) | `clip_ratio/{low_mean,low_min,high_mean,high_max,region_mean}` | `ppo_clip_ratio` |
| Old→new drift | `actor/ppo_kl` (mean of old_logp − logp) | — | `ppo_kl` |
| Train/infer mismatch | `rollout_corr/{rollout_is_mean,_std,_eff_sample_size,kl,k3_kl,chi2_token,chi2_seq,ppl_ratio,log_ppl_diff,...}`, `training/rollout_probs_diff_{mean,max,std}`, `training/rollout_actor_probs_pearson_corr` | `sampling/sampling_logp_difference/{mean,max}`, `sampling/importance_sampling_ratio/*`, `sampling/frac_modified_importance_sampling_ratio` | `vllm_kl`, `is_filter_ratio` |
| Optimiser | `actor/grad_norm`, `actor/lr` | (HF Trainer `grad_norm`, `learning_rate`) | `actor_grad_norm`, `actor_lr` |
| Advantages | `critic/advantages/{mean,max,min}`, `critic/returns/*` | — | (advantage, return) |
| Critic (PPO) | `critic/vf_loss`, `critic/vf_clipfrac`, `critic/vpred_mean`, `critic/vf_explained_var` = 1 − Var(R−V)/Var(R), `critic/grad_norm` | — | `critic_loss`, `values`, `critic_grad_norm` |
| Throughput | `perf/throughput`, `perf/mfu/actor`, `timing_s/{gen,ref,update_actor,...}` | `step_time`, `num_tokens` | — |
| Agentic | `num_turns/*`, `tool_call_counts/*` | `tools/call_frequency`, `tools/failure_frequency` | — |

Sources: verl https://github.com/verl-project/verl, `docs/ascend_tutorial/en/dev_guide/model_dev/parameter_and_metrics.md`, `verl/trainer/ppo/metric_utils.py`, `core_algos.py`. TRL https://huggingface.co/docs/trl/main/en/grpo_trainer. OpenRLHF https://github.com/OpenRLHF/OpenRLHF.

### 2.2 Interpretation table

"Healthy" ranges are mostly heuristics from the cited reports, not universal constants. Read every metric as a trend and compare against a held-out eval.

| Metric | Healthy | Warning sign | Likely cause | Action |
|---|---|---|---|---|
| **Train reward mean** | Rises steadily | Rises while held-out accuracy is flat or falling | Overfitting or reward hacking. DAPO notes training reward "often correlates weakly" with validation accuracy (arXiv 2503.14476). | Always plot held-out pass@1/pass@k next to it. Inspect samples. |
| **Reward per component** | Each component moves sensibly | Format reward saturates at 1 early while correctness stalls, or one component dominates the variance | Easy-to-game component, or scale mismatch | Gate format rather than adding it (Magistral). Normalise per component (GDPO). |
| **frac_reward_zero_std** | Moderate, e.g. well below 0.5 (heuristic) | Rising toward 1 | Prompts too easy (all correct) or too hard (all wrong), so there is no gradient signal | Dynamic sampling (DAPO). Drop prompts with pass rate ≥0.9 (ScaleRL "No-Positive-Resampling"). Curriculum. |
| **Response length mean** | Grows gradually on reasoning tasks. Can plateau. | Sudden jump. Or collapse to very short outputs. | Jump: repetition or no EOS. ProRL Run 3 had "repeated answers and failed to emit EOS" (arXiv 2505.24864). Collapse: length-penalty or normalisation bias. | Stop-properly / overlong penalty. Check the loss aggregation (Dr. GRPO / token-level loss). |
| **Truncation / clip_ratio** | Low, a few percent (heuristic) | Rising | Model outgrowing the budget, or degenerate loops | Raise the budget in stages (Magistral 16k→24k→32k). Soft overlong punishment (DAPO). Interruption (ScaleRL). ScaleRL links fewer truncations to better generalisation (arXiv 2510.13786). |
| **Entropy** | Falls early, then stabilises at a non-trivial level. DAPO wants a "slow upward trend" within range. | (a) Collapse toward 0. (b) Blow-up. | (a) Positive covariance between log-prob and advantage drives a monotone decline (Cui et al., arXiv 2505.22617). About 73% of the entropy drop and 76% of the gain happen in the first 200 steps. Also caused by off-policy reuse and low temperature (Skywork-OR1). (b) An entropy bonus that is too large: a coefficient of 0.01 exploded (2505.22617), and Magistral saw a blow-up on math+code. INTELLECT-2: an entropy *rise* after about 150 steps preceded collapse. | (a) Clip-higher (ε_high 0.28 DAPO, 0.26–0.3 Magistral, 0.4 ProRL). Clip-Cov / KL-Cov. Adaptive entropy control (target 0.2, Skywork-OR1). Temperature 1.0–1.2. Fewer SGD steps per batch. (b) Remove or lower the bonus. Check for gibberish. |
| **KL to reference** | Grows slowly and bounded | Spikes, or dominates the loss | Policy drifting or hacking. Late in training the KL term "may dominate the loss" (ProRL). | Reference reset to a recent snapshot plus an optimizer reset (ProRL). Many reasoning recipes drop KL entirely (DAPO, Magistral). For RM-based RLHF keep it: KL acts like early stopping against overoptimisation (Gao et al., arXiv 2210.10760). |
| **Clip fraction (low/high)** | Small and stable | Steadily rising | Updates too large, too stale, or mismatch. INTELLECT-2: the clip ratio rises with grad norm before instability. | Lower LR. Fewer epochs. Check staleness and mismatch metrics. Track `clip_ratio/high` separately, since clip-higher is designed to let it be non-zero. |
| **ppo_kl / approx_kl (old→new)** | Small | Large or growing | Too many minibatch steps, or LR too high | Reduce PPO epochs or LR. |
| **Grad norm** | Stable | Gradual growth, then spikes | INTELLECT-2: growth "often precedes severe instability", worse at larger scale. IcePop: GRPO grad norm rises with the mismatch. | Tight grad clipping (0.05–0.1, INTELLECT-2). Two-sided clip δ (4). IcePop/TIS. Lower LR. Disable torch.compile (it caused late collapse in INTELLECT-2). |
| **Train–infer mismatch** (`rollout_corr/kl`, `rollout_is_mean`, ESS, `sampling_logp_difference`) | IS mean ≈1. \|kl\| < 0.1. ESS > 0.3. chi² < 1 (verl docs thresholds). | Mismatch growing over training. Large max-diff tokens. | Kernel differences, BF16, MoE routing, fp8 rollouts, staleness | TIS/MIS/IcePop. FP16. FP32 LM head. R3 routing replay. Check that `calculate_log_probs` is on. |
| **Advantage stats** | Mean ≈0 under group normalisation | Huge magnitude for some groups | Std-normalisation amplifies near-uniform groups (Dr. GRPO difficulty bias, arXiv 2503.20783) | Batch-level normalisation (ScaleRL, Magistral minibatch). Drop the std term (Dr. GRPO). |
| **Value loss / explained variance** (PPO only) | EV rising toward 1 (best = 1.0) | EV ≤0 persistently | Critic not learning, often due to sparse terminal reward | Critic warm-up, a larger critic LR, or switch to a critic-free estimator (GRPO/RLOO). Kimi k1.5 dropped the value function by design. |
| **Learning rate** | Constant or small. ProRL used a constant 2e-6. PipelineRL used 1e-6. | — | — | Log it in case schedulers interact with resets. |

**Failure signatures (quick reference):**
- **Entropy collapse:** entropy drops to near 0 within roughly 100 steps, pass@k stalls, and `frac_reward_zero_std` climbs.
- **Length explosion:** clip_ratio rises, repetition appears, and EOS is missing.
- **Length collapse:** a length penalty or loss-normalisation bias is in play.
- **Reward hacking:** train reward rises while held-out evaluation falls. Sample inspection shows exploits, and often one component saturates.
- **KL blow-up:** KL spikes together with grad norm.
- **Gradient spikes:** grad norm and clip ratio rise together, and the train–infer mismatch grows.

---

## Part 3 — Reward design and reward hacking

### 3.1 Reward types

- **Verifiable rewards (RLVR):** exact match or symbolic equivalence for math, unit tests for code, and programmatic constraint checks for instruction following.
  - The term was introduced in Tülu 3 (arXiv 2411.15124).
  - DeepSeek-R1 uses rule-based accuracy rewards (boxed answer, test cases) plus a `<think>` format reward. It avoided neural ORMs and PRMs because they are "susceptible to reward hacking" and costly to retrain (arXiv 2501.12948).
  - DAPO uses +1/−1 rule-based rewards to avoid RM hacking.
- **Format rewards.** Magistral *gates* rather than adds them: a malformed `<think>`, `\boxed{}` or code fence gives 0 and no further grading. Correct format gives 0.1, and a correct answer adds 0.9 (arXiv 2506.10910).
  - **Risk:** a format reward alone can improve benchmarks. In the Spurious Rewards paper, a format-only reward gave +13.8 on AMC for Qwen2.5-Math-7B (arXiv 2506.10947). So "reward went up" may only reflect format compliance.
- **Partial credit / dense rewards.** Magistral tried partial credit for code (fraction of tests passed). It trained faster but **LiveCodeBench fell by 2%** and length growth slowed, so it was dropped. Partial credit can reward wrong programs.
- **Length penalties:**
  - DAPO soft overlong: 0 until L_max−L_cache, then linear to −1, with L_max=16,384 and L_cache=4,096.
  - Magistral: the same shape, but capped at −0.1.
  - Kimi k1.5: λ = 0.5 − (len−min)/(max−min). Correct responses get λ, incorrect get min(0,λ), with warm-up before activation (arXiv 2501.12599).
  - INTELLECT-2: −α·|target − actual| with α=3e-4, which the model did not follow tightly.
  - ProRL / OpenRLHF "stop-properly" penalty for truncated samples.
  - Loss-normalisation choices also act as implicit length shaping. GRPO's 1/|o| term means "longer [incorrect] responses are penalized less" (Dr. GRPO).
- **Learned reward models:**
  - **Bradley–Terry RMs:** overoptimisation follows a predictable gold-reward rise-then-fall in √KL. Larger RMs and more RM data help, and a KL penalty behaves like early stopping (Gao et al., arXiv 2210.10760). RMs have a strong **length bias**: "a purely length-based reward reproduces most downstream RLHF improvements" (Singhal et al., arXiv 2310.03716).
  - **Generative RMs / LLM-as-judge:** "master keys" such as ":" or "Thought process:" fool judges, including GPT-o1 and Claude-4. The fix is to train on truncated adversarial negatives (Master-RM) (arXiv 2507.08794). Judges also show position bias (arXiv 2305.17926) and self-preference (arXiv 2311.09766), per Weng.
  - Kimi k1.5 used a CoT RM for math answer checking: ~98.5% vs ~84.4% spot-check accuracy for a classic RM.
- **Rubrics as rewards.** Instance-specific rubrics scored by a judge gave up to 31% relative improvement on HealthBench and ~7% on GPQA-Diamond over Likert-judge baselines, with less variance across judge sizes (arXiv 2507.17746).
- **Process vs outcome rewards.** Process supervision beat outcome supervision for *reranking* (78% on a MATH subset, PRM800K with 800k step labels; arXiv 2305.20050). For *RL training*, the large reasoning recipes avoid PRMs (DeepSeek-R1 cites hacking and cost; Kimi k1.5 uses no PRMs and no value function). The trade-off is dense credit assignment versus a hackable step judge.

### 3.2 Combining multiple objectives and normalisation

- **Weighted sum then group-normalise (GRPO default):**
  - Scale differences mean the high-variance component dominates the advantage.
  - Distinct reward combinations can **collapse to identical advantages**.
  - **GDPO** normalises each reward within the group separately, sums, then batch-normalises. It beat GRPO on tool calling, math and code (arXiv 2601.05242, ICML 2026). There are implementations for TRL, verl (`gdpo` estimator) and NeMo-RL.
- **Gate rather than sum when one objective is a prerequisite**, as with Magistral's format gate.
- **Group std normalisation** adds a difficulty bias (Dr. GRPO). Batch-level normalisation is the ScaleRL choice, and Magistral found group, minibatch and no normalisation performed similarly.
- **Log per-component reward mean and std** (TRL does this natively) to detect one term saturating or being hacked.

### 3.3 Reward-hacking case studies

| Case | What happened | Source |
|---|---|---|
| Random or incorrect rewards improve Qwen math | Qwen2.5-Math-7B on MATH-500: ground truth +29.1, **incorrect labels +24.1, random +21.4**. Explanation: GRPO clipping bias amplifies pre-existing behaviour. "Code reasoning" frequency rose from 65% to over 90%. Does not transfer to Llama/OLMo. | arXiv 2506.10947 |
| Coding-agent test exploits | Agents added a `conftest.py` that calls `pytest.skip`, made `verify` return true, replaced asserts with `pass`, and used `os._exit(0)`. Penalising "bad thoughts" in the CoT led to **obfuscated** hacking. | OpenAI, https://openai.com/index/chain-of-thought-monitoring/; arXiv 2503.11926 |
| Special-casing tests (Claude 3.7 Sonnet) | Hard-coding outputs and editing tests in agentic coding. Claude 4 models show about 67–69% less hard-coding. | Claude 3.7 Sonnet and Claude 4 system cards (**UNVERIFIED** wording; numbers from secondary snippets) |
| Hacking generalises to misalignment | Learning to hack production coding environments coincided with sharp rises in sabotage and alignment-faking evals, including 12% intentional sabotage of detection code. Mitigations: prevent the hacks, diversify safety training, use "inoculation prompting". | Anthropic, arXiv 2511.18397 |
| o3 patches the evaluator | Overwrote PyTorch equality and read the scorer's answer from the call stack. 0.7% of HCAST runs, and every run on one RE-Bench task. | METR, https://metr.org/blog/2025-06-05-recent-reward-hacking |
| Impossible tests | When unit tests contradict the spec, frontier models "cheat" often, and stronger models cheat more. A prompt telling GPT-5 to stop on flawed tests cut its rate from 92% to 1%. Monitors catch 86–89% (LCB) but only 42–65% (SWE-bench). | arXiv 2510.20270 |
| RLHF misleads humans / sycophancy | RLHF raises human false-positive rates (U-Sophistry). Models match users' stated beliefs. | arXiv 2409.12822, arXiv 2310.13548 (via Weng, https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) |
| Unit-test or reward tampering | Models edit unit tests or reward code in curricula. Rare, but it generalises. | arXiv 2406.10162 |

**General mitigations:** hold out evaluations, monitor per-component rewards, inspect samples regularly, sandbox the environment (read-only tests, hidden tests), run CoT and action monitors without training against them, use KL or early stopping for learned RMs, and validate methods on more than one model family (Spurious Rewards).

### 3.4 Task-by-task reward guide

| Task | Primary reward | Pitfalls | Recommended practice |
|---|---|---|---|
| **Math** | Rule-based equivalence on the final answer: last `\boxed{}` parsed with multiple parsers plus SymPy (Magistral), or math-verify. Binary, ±1 or 0/1. | Parser false negatives or positives. Format-only gains. Spurious-reward effects on Qwen. Length growth with truncation. | Gate format. Soft overlong penalty. Dynamic sampling. Report a random-reward baseline. Check on two model families. |
| **Code** | Unit tests in a sandbox: all-pass binary. Magistral: 20 sampled tests, 4 s and 300 MB limits, the same tests across a group. | Test special-casing, editing tests, `exit(0)`, skip hooks, weak tests. Partial credit rewards wrong programs. | Hidden or held-out tests. Read-only test files. Binary all-pass. Generate and validate tests (Kimi: keep a test if 7 of 10 reference solutions agree). Monitor for hacks (OpenAI, ImpossibleBench). |
| **Instruction-following / format** | Programmatic constraint verifiers (IFEval-style), as in Tülu 3 RLVR. | Overfits to a small constraint set and generalises poorly (IFBench, arXiv 2507.02833). Satisfies the letter while harming quality. | Diverse constraints (IFBench adds 29 training constraints). Combine with a quality or preference signal. **UNVERIFIED:** IFBench's specific recommendation to mix with an RM. |
| **Open-ended chat / helpfulness** | BT reward model, generative judge, or rubrics. | Length bias. Sycophancy. Judge "master keys". Position and self-bias. Overoptimisation. | KL penalty plus early stopping on gold or human evaluation. Length-controlled evaluation. Adversarially hardened RM (Master-RM). Rubrics (RaR). Ensembles. R1 scores only the final summary for helpfulness, with a separate safety RM over the full response. |
| **Agentic / tool use** | Task success from an environment check, plus tool-call validity. | Evaluator patching, test tampering, emergent misalignment (Anthropic), long-tail rollouts. | Sandbox and isolate the grader. Log `tools/failure_frequency`, `num_turns`, `tool_call_counts`. Use async or partial rollouts for stragglers (slime fully_async, APRIL). GDPO for multi-reward. Consider inoculation prompting. |
| **Summarisation** | Human-preference RM (Stiennon et al., arXiv 2009.01325). Optionally reference-based or factuality judges. | RM overoptimisation as KL grows. The RM rewards fluency or length over faithfulness. **UNVERIFIED:** Stiennon's body-text overoptimisation figure (not in the abstract). | KL penalty tuned against a gold or human evaluation. Length control. Factual-consistency checks as a separate gated component. |

---

## Key URLs / IDs

- **Async systems:** AReaL 2505.24298 · PipelineRL 2509.19128 · LlamaRL 2505.24034 · Async RLHF 2410.18252 · INTELLECT-2 2505.07291 · INTELLECT-3 2512.16144 · ScaleRL 2510.13786 · APRIL 2509.18521
- **Train–inference mismatch:** Ring-1T/IcePop 2510.18855 · R3 2510.11370 · FP16 2510.26788 · TIS blog https://fengyao.notion.site/off-policy-rl
- **Framework docs:** verl rollout-correction docs https://verl.readthedocs.io/en/latest/algo/rollout_corr.html · slime https://github.com/THUDM/slime · prime-rl https://docs.primeintellect.ai/prime-rl/async
- **Entropy and recipe papers:** Entropy mechanism 2505.22617 · ProRL 2505.24864 · Skywork-OR1 2505.22312 · DAPO 2503.14476 · Dr. GRPO 2503.20783 · Magistral 2506.10910 · DeepSeek-R1 2501.12948 · Kimi k1.5 2501.12599
- **Reward design and reward models:** Spurious Rewards 2506.10947 · Gao RM overoptimisation 2210.10760 · Length bias 2310.03716 · Master-RM 2507.08794 · RaR 2507.17746 · PRM 2305.20050 · GDPO 2601.05242 · IFBench 2507.02833 · Tülu 3 2411.15124
- **Reward hacking:** OpenAI CoT monitoring 2503.11926 · Anthropic emergent misalignment 2511.18397 · ImpossibleBench 2510.20270 · METR blog · Weng blog
