# Listing 1: the unmodified learning algorithm (TD3, SAC, PPO)

Mode `vanilla` of `scripts/run_final.py`.  There is no separate implementation: the
unmodified algorithm is the CALF step function with the decision rule switched off, so that
all three agents of the paper share one code path.  Line numbers refer to `code/`.

## How "unmodified" is obtained

`scripts/run_final.py` l. 97-102 gives every `vanilla` run `p_relax = 1`, `lambda = 1`,
`residual = 0`.  In the step function this means:

* `rule = lam < 1.0` is false, so the fallback region is never entered
  (`calf_envelope/agents/calf_td3_ar.py` l. 202-203; PPO: `calf_ppo_ar.py` l. 260-261);
* the relaxation probability stays `p_relax lambda^t = 1`, so `accept = ce | (U < 1)` is
  always true and the candidate is always applied (l. 210-212; PPO l. 268-272).

The critic score, the record and the band are still computed and recorded as statistics,
but they never change the applied action.  The comparison-function coefficients from the
presets are present in the configuration of all modes and are irrelevant here.

## TD3 (CleanRL defaults; `TD3Config`, `agents/calf_td3.py` l. 99-118)

```
for every environment step t (all seeds in parallel under jax.vmap; run_steps, calf_td3_ar.py l. 256-257):
    if global_step < 25 000:  a ~ U(A)                                    # l. 196-197
    else:                     a = clip(mu(s) + N(0, (0.1 * scale)^2), A)  # _propose, l. 185-189
    s', r, truncated, terminated = env.step(s, a)                         # l. 216
    store (s, a, r, s', terminated) in the replay buffer (size 1e6)        # l. 222-232
    if the episode ended: reset the environment (auto-reset)               # l. 234-251
    if global_step > 25 000: TD3 update                                   # l. 252; _update l. 132-183
        target = r + 0.99 (1 - terminated) min_i Q'_i(s', clip(mu'(s') + clip(N(0, 0.2^2), -0.5, 0.5) * scale, A))
        two critics, MSE loss, Adam 3e-4, batch 256
        every 2nd step: actor loss -Q_1(s, mu(s)), soft target update tau = 0.005
```

Networks (`agents/calf_td3.py` l. 46-93): two hidden layers of 256 ReLU units, PyTorch-style
uniform initialisation, tanh output scaled to the action box.  Truncation bootstraps, termination does not.
Deviation from CleanRL noted in the code: the target-policy noise is clipped to the action box
per component (l. 141-142).

## SAC (CleanRL `sac_continuous_action.py`; `SACConfig`, `agents/calf_sac_ar.py` l. 44-59)

Same step function (`CalfSACAR` inherits `_step_ar`).  Candidate: `a ~ U(A)` for the first 5 000
steps, then a sample of the squashed Gaussian policy (`_sample`, l. 112-119; `_propose`, l. 121-122).
Update (`_update`, l. 135-193): soft TD target with fixed temperature alpha = 0.2 (paper runs),
critic Adam 1e-3, policy Adam 3e-4, batch 256, every 2nd step two policy updates, target critics
updated every step with tau = 0.005.  The temperature is not tuned in the paper runs (`alpha=0.2`
in every `FN8_sac_*/meta.json`).

## PPO (CleanRL `ppo_continuous_action.py`; `PPOConfig`, `agents/calf_ppo_ar.py` l. 45-64)

Step (`_step_ar`, l. 248-312): observation normalisation (running mean/std, clip 10), action
`a ~ N(mean(s), std)` applied clipped to the bounds (l. 254-256, 272); reward normalisation by the
running std of the discounted return (l. 277-280); the rollout stores the unclipped sample.
After every 2048 steps (`run_steps`, l. 314-326) one update (`_update`, l. 187-245): GAE (gamma 0.99,
lambda 0.95), 10 epochs x 32 minibatches, clipped surrogate (0.2) and clipped value loss, Adam with lr
3e-4 annealed linearly to 0 over the run, gradient norm 0.5, no entropy bonus.  In `vanilla` the mask
`pi_mask = accept` is 1 at every step, so the surrogate uses every step as in CleanRL.

## Training protocol (`scripts/run_final.py`)

* 10 seeds (`jax.random.PRNGKey(seed)`, l. 103), trained together under `jax.vmap` (l. 116-117).
* Budgets: 1.5e6 steps (TD3, SAC), 5e6 (PPO); learners saved every 5e4 (TD3, SAC) or 2.5e5 (PPO) steps
  (`ckpt_*.pkl`, l. 151-160: weights and record state; no replay buffer, no optimiser state).
* Per-episode statistics in `episodes.npz` (`episode_stats`, `calf_td3_ar.py` l. 279-299):
  return `ret`, success `goal`, length, end step, shares `nab`/`crit`/`band_reject`.

## Evaluation protocol (`scripts/eval_ckpt.py`, identical for all three agents)

For every saved learner (`ckpt_<step>.pkl`) and every run: 50 episodes from fresh initial states,
the same 50 keys for every run and checkpoint (`PRNGKey(2026)`, l. 138), episode length 10 x the
training length (l. 120), learning off.  The applied action is the deterministic policy: TD3 actor
output, SAC `tanh(mean)`, PPO the Gaussian mean (l. 50-56), clipped to the bounds (l. 84-85).
Recorded per episode (l. 86-99): success (goal reached before the end), the step of goal entry
`t_goal`, the return until termination.  Output `eval_ckpt.npz`, arrays (checkpoints, runs, episodes).
Tables 3 and 4 use the last checkpoint; Fig. 3 (right columns) uses all of them.
