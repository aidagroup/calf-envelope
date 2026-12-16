# Listing 2: Residual RL as implemented

Mode `residual` of `scripts/run_final.py` (baseline of Tables 3, 4 and Fig. 3).  The learner
outputs a correction that is added to the nominal action; there is no decision rule.
Line numbers refer to `code/`.

## Setting (`scripts/run_final.py` l. 97-102)

`residual = 1`, `p_relax = 1`, `lambda = 1`: the fallback region is off (`rule = lam < 1` is
false) and the candidate is always "accepted"; the residual flag then replaces the applied action.

## Step (TD3 and SAC: `calf_envelope/agents/calf_td3_ar.py` `_step_ar`; PPO: `calf_ppo_ar.py` `_step_ar`)

```
a      = candidate of the learner                  # as in Listing 1 (random warm-up, then policy + noise / sample)
u_0    = pi_0(s)                                    # env.fallback, l. 211 (PPO l. 269)
u      = clip(u_0 + a, A)                           # l. 213-214 (PPO l. 271-272)
s', r, truncated, terminated = env.step(s, u)       # l. 216 (PPO l. 273)
TD3/SAC: store (s, a, r, s', terminated)            # the residual a, not u (l. 227)
PPO:     rollout stores a and log pi(a | s)          # l. 285-287; pi_mask = 1 at every step
learner update: unchanged (Listing 1)
```

The critic therefore learns Q(s, a) of the residual a, and the policy is updated exactly as the
unmodified learner.  The exploration noise (TD3) or sampling (SAC, PPO) acts on the residual.

## Evaluation protocol (`scripts/eval_ckpt.py`)

As in Listing 1 (50 episodes, 10 x training length, same keys, learning off), with the applied action
`clip(pi_0(s) + a_det)`, where `a_det` is the deterministic residual (TD3 actor, SAC `tanh(mean)`,
PPO mean): `eval_ckpt.py` l. 84-85.  The training-time standalone evaluation (`eval.jsonl`,
`CalfTD3AR.evaluate`, `calf_td3_ar.py` l. 259-276; PPO l. 328-345) uses the same composition.
