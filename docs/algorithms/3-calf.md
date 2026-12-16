# Listing 3: CALF (critic monotone envelope) as implemented

Mode `moderate` of `scripts/run_final.py` (f = 0.35; the relaxation-fraction study also uses
`conservative` f = 0.10, `high` f = 0.70, `open` f = 0.95).  The learner (TD3, SAC or PPO) is the
unmodified one of Listing 1; the decision rule chooses at every step between the learner's
candidate and the nominal policy pi_0.  Line numbers refer to `code/`; `K.` is
`calf_envelope/agents/kappa.py`.

## Parameters (fixed before training)

| symbol | value / rule | code |
|---|---|---|
| comparison functions | `kappa_low(d) = k_low d^2`, `kappa_up(d) = k_up d^(1/2)` | `K.bounds`, l. 68-70; coefficients in `presets.py` (from `scripts/kappa_calibrate.py`, `scripts/kappa_choose.py`) |
| goal distance d | task-specific (`docs/environments.md`) | `K.goal_distance`, l. 38-41 |
| ceiling Q_bar | TD3, PPO: 0, or the one-time bonus (robot: 50); SAC: + `alpha_hat gamma/(1-gamma) max(0, sum log(high - low))` | `K.q_upper`, l. 44-46; `CalfSACAR._q_upper`, `calf_sac_ar.py` l. 124-127 |
| margin nu_bar | reward range over S_0 x A (`env.reward_range_s0()`); robot: 0.01 | `run_final.py` l. 85 |
| relaxation factor lambda | solves `(1/T_ref) sum_{t<T_ref} lambda^t = f` | `nab_lambda`, `agents/calf_td3.py` l. 407-417; `run_final.py` l. 99 |
| p_relax | 1 | `run_final.py` l. 97 |

The recorded values per task are in `configs/<run>.json` and Table 5 (`artifacts/tables/appendix_tasks.tex`).

## Episode start (`_record0` + reset, `calf_td3_ar.py` l. 115-121, 234-251)

```
S_0 ~ initial distribution;  d_0 = d(S_0)                                # K.new_episode, l. 64-65
q_0 = score of the nominal action pi_0(S_0)                               # TD3/SAC: min_i Q'_i(S_0, pi_0(S_0)); PPO: sigma V(S_0)
Q_dagger = Q_bar - clip(Q_bar - q_0, kappa_low(d_0), kappa_up(d_0))       # K.record0, l. 78-81
relax = p_relax
SAC only: alpha_hat = max(alpha_hat, alpha)  (constant here, alpha = 0.2)   # calf_sac_ar.py l. 129-133
```

## One step (`CalfTD3AR._step_ar`, `calf_td3_ar.py` l. 192-254; PPO `CalfPPOAR._step_ar`, `calf_ppo_ar.py` l. 248-312)

```
A~   = learner candidate (Listing 1: warm-up uniform, then policy + noise / sample)   # l. 196-197
q    = score:  TD3/SAC  min(Q'_1, Q'_2)(S_t, A~)       (target critics)              # _score l. 112-113, l. 198
             PPO       sigma_t V(S_t)  (value in reward units, action-independent)    # calf_ppo_ar.py l. 258
d    = d(S_t)
in_S0kappa = S_t in S_0  or  kappa_low(d) > kappa_up(d_0)                              # l. 202-203; K.outside_reach l. 84-86
improved   = q > Q_dagger + nu_bar                                                     # l. 204-205
plausible  = Q_bar - q >= kappa_low(d)                                                 # K.plausible l. 73-75; l. 206
CE         = improved and plausible and not in_S0kappa                                 # l. 207
accept     = (CE  or  U(0,1) < relax)  and not in_S0kappa                              # l. 210
A_t  = A~ if accept else pi_0(S_t)                                                     # l. 211-212
S_{t+1}, r, truncated, terminated = env.step(S_t, A_t)                                 # l. 216
if CE: Q_dagger = q                                                                    # l. 247
relax = relax * lambda                                                                 # l. 248
learner receives the applied transition (S_t, A_t, r, S_{t+1}, terminated):
    TD3/SAC: replay buffer (every step, also pi_0 steps)                               # l. 222-232
    PPO: rollout; the policy surrogate uses only steps with accept = 1 (pi_mask),
         value targets and GAE use every step                                          # l. 285-287; _update l. 207-224
if the episode ended: auto-reset, new record and relax = p_relax (episode start above)  # l. 234-251
learner update as in Listing 1 (TD3/SAC every step after warm-up; PPO every 2048 steps) # l. 252
```

Recorded per step (`StepRecord`, l. 76-91; per episode in `episodes.npz` by `episode_stats`, l. 279-299):
`accepted` (= `nab`, learner applied), `crit` (= CE), `band_reject` (= improved and not plausible and not in
S_0^kappa).  Table 6 is the length-weighted mean of `band_reject`; Table 7 splits the steps into CE
(`crit`), relaxation (`nab - crit`) and pi_0 (`1 - nab`) (`release/appendix_tables.py`).

Not used in the paper: `relax_only` / `ce_only` ablations (`Gate.no_ce`, `p_relax = 0`) and the training-time
margin scale `nu_scale` (runs `FN8_td3_*_nu`, `Gate.nu_scale`, l. 204).

## Evaluation protocol (`scripts/eval_ckpt.py`)

Same as Listing 1 (50 episodes, the same keys `PRNGKey(2026)` for every run and checkpoint, 10 x the
training length, learning off), with the decision rule on and the frozen critic of the checkpoint
(`make_eval`, l. 47-99): the candidate is the deterministic policy (TD3 actor, SAC `tanh(mean)`, PPO mean),
scored by the saved target critics (PPO: the saved value net and return statistics), the record, the
band, S_0^kappa and the relaxation exactly as above (l. 66-85).  Within an episode the record is updated
on every CE acceptance; every evaluation episode starts with its own record and `relax = p_relax`.

Post-hoc margin study (Fig. 4, `eval_nu.npz`): the same protocol on the TD3 CALF runs, every third
checkpoint, with the margin replaced by `omega * nu_bar`, omega in {1/16, 1/4, 1, 4, 16, 64, 256, inf}
(`--nu-scales`, l. 80: `improved = q > best + nu * nu_scale`; omega = inf switches the critic test off).
