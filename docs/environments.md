# The seven environments

All seven tasks are pure JAX functions (`reset(key) -> (state, obs)`,
`step(state, a) -> (state, obs, reward, truncated, terminated)`), built by
`calf_envelope.envs.tasks.make_task(env, **env_kw)` with the name and options of
`calf_envelope/presets.py` (`PRESETS[task]["env"]`, `task_kwargs(task)`).
Everything below is read from the code; line numbers refer to `code/calf_envelope/`.
The paper's appendix (Section "Environments") describes the same tasks; the cross-check
at the end lists every point where the two texts could be read differently.

Common interface used by the decision rule (`agents/kappa.py`, `agents/calf_td3_ar.py`):

| method / attribute | meaning |
|---|---|
| `fallback(state, obs)` | the nominal policy pi_0, clipped to the action bounds |
| `goal_reached(state)` | the episode ended in the goal set G (success flag of the terminal state) |
| `goal_dist(x)` or `kappa_dist(state)` | goal distance d used by the comparison functions (`kappa.goal_distance`, l. 38-41) |
| `in_fallback_region(state)` | the fallback region S_0 (`calf_td3_ar.fallback_region`, l. 94-95; absent = empty) |
| `reward_range_s0()` | r+ - r- over S_0 x A: the margin nu_bar (rule `nu_eta = 1`, `scripts/run_final.py` l. 85) |
| `q_upper` | ceiling Q_bar of the return (0 unless a one-time bonus exists; `kappa.q_upper`, l. 44-46) |
| `in_contaminated_area(state)` | an extra episode statistic (failure flag, AUV contamination, robot post-catch) |

Generic mechanics (`envs/goal_tasks.py`, class `GoalTask`, l. 39-132; used by pendulum,
two-tank, omnibot and lander): the per-step reward is `-reward_scale * cost(x, u) ** cost_power`
with the running cost evaluated at the state before the transition (`envs/base.py` `Env.step`,
l. 105-113, called from `GoalTask.step`, l. 114-123); `cost_power = 1` for all four tasks.
The state is propagated by `n_substeps = 10` explicit Euler steps of `dt / 10` per control
period (`Env.integrate`, `envs/base.py` l. 92-99).  The episode terminates with success when
the state enters G and with failure (reward `-fail_penalty`) when it leaves the workspace box
(`GoalTask.terminal`, l. 108-112); it is truncated after `n_steps` steps.  The fallback region
is `S_0 = {x : goal_dist(x) <= s0_radius}` (`GoalTask.in_fallback_region`, l. 96-97), plus
task-specific additions listed below.  The CartPole, AUV and robot tasks implement the same
interface in their own modules.

The options below are the presets (`calf_envelope/presets.py`), which equal the recorded
`env_kw` of every run (`data/results/final/FN8_*/meta.json`; checked by
`code/release/make_configs.py`).

## Pendulum (`pendulum`)

* Code: `envs/goal_tasks.py` `pendulum_goal` (l. 394-404), `PendulumGoalTask` (l. 371-391);
  system `envs/systems.py` `Pendulum` (l. 26-96).  Preset: `env="pendulum_g"`, `env_kw=dict(s0_radius=0.2)`.
* Dynamics: state (theta, omega), theta from the upright position; torque tau in [-0.1, 0.1];
  `dtheta = omega`, `domega = (0.5 m g l sin(theta) + tau) / I`, m = 0.127, l = 0.337, g = 9.81,
  I = m l^2 / 3; dt = 0.01, 10 Euler substeps (`Pendulum.dynamics`, l. 63-65).
* Observation: (theta, omega), angle not wrapped (`obs_mode="calf"`, l. 70-73).
* Reward: `-0.5 (wrap(theta)^2 + 0.1 omega^2 + 0.001 tau^2)` (`Pendulum.cost` l. 67-68, `reward_scale=0.5`).
* Initial states: uniform on [-pi, pi] x [-1, 1] (`GoalTask.reset` with `init_low/high`, l. 403-404).
* Episode length T = 1002 (`n_steps`, l. 400); no workspace limit, `fail_penalty = 0`.
* Goal set: |wrap(theta)| <= 0.1 and |omega| <= 0.5 (l. 378-382); goal distance
  `0.1 * max(0, max(|wrap(theta)|/0.1, |omega|/0.5) - 1)` (l. 384-386).
* Fallback region: d <= d* = 0.2.
* Nominal policy (`Pendulum.nominal_action`, l. 84-93): energy E = m g l (cos theta - 1)/2 + I omega^2/2;
  `tau = -0.03 sign(omega E)` while cos(theta) <= cos(pi/10) or |omega| > 0.2, else the PD
  `tau = -0.6 sin(theta) - 0.2 omega`; clipped to [-0.1, 0.1].

## CartPole swing-up (`cartpole`)

* Code: `envs/cartpole_goal.py` `CartPoleGoalTask` (l. 25-90); physics, reward and fallback
  `envs/cartpole.py` `CartPoleSwingup` (l. 46-139).  Preset: `env="cartpole_g"`, `env_kw=dict(s0_radius=1.0)`.
* Dynamics (`CartPoleSwingup._physics`, l. 80-88): state (x, v, theta, omega), theta = 0 upright;
  force F in [-10, 10]; m_c = 1, m_p = 0.1, half length l = 0.5, g = 9.8; one explicit Euler step, dt = 0.02.
* Observation: (x, v, cos theta, sin theta, omega) (l. 71-73).
* Reward, after the transition: `-0.5 wrap(theta)^2 - 0.5 clip(x, -5, 5)^2 - 0.05 omega^2 - 0.05 v^2` (l. 75-78).
* Initial states: (0, 0, pi, 0) + uniform [-1, 1] x [-1, 1] x [-pi, pi] x [-1, 1] (l. 90-92),
  i.e. theta uniform in [0, 2 pi].
* Episode length T = 1000; no workspace limit and no failure.
* Goal set: in observation coordinates, |obs - (0, 0, 1, 0, 0)| < (0.3, 0.3, 0.05, 0.05, 0.05)
  componentwise (`cartpole_goal.py` l. 21-22, 54-59); goal distance = max normalised error - 1, floored at 0 (l. 67-68).
* Fallback region: d <= d* = 1.0 (in units of the tolerances).
* Nominal policy (`CartPoleSwingup.fallback`, l. 116-139): energy pumping with feedback on the cart
  position (gains 2.2, 0.6, 0.8, swing reference 4.10 sin theta), blended by a smoothstep around
  cos(theta) = 0.82 (width 0.05) into the PD `F = 77.76 theta + 8.07 x + 20.72 omega + 11.18 v`;
  a full-force brake against the cart velocity when |v| > 4.5 and |x| > 0.75; clipped to [-10, 10].

## Two-tank system (`2tank`)

* Code: `envs/goal_tasks.py` `twotank_goal` (l. 347-368), `TwoTankGoalTask` (l. 319-344);
  system `envs/systems.py` `TwoTank` (l. 178-243).
  Preset: `env="2tank_g"`, `env_kw=dict(fb_umax=0.35, s0_radius=0.05, box=0.5, s0_level=0.45)`.
* Dynamics (`TwoTank.dynamics`, l. 211-217): state x = (x0, x1), inflow u in [0, 1];
  `dx0 = (-x0 + 1.3 u) / 18.4`, `dx1 = (-x1 + x0 + 0.2 x1^2) / 24.4`; dt = 0.1, 10 Euler substeps.
  x0 is the tank fed by the inflow (h_2 in the paper) and x1 the other one (h_1).
* Observation: x - 0.4 (l. 222-225).
* Reward: `-0.1 * 10 ((x0 - 0.4)^2 + (x1 - 0.4)^2)` = `-((x0 - 0.4)^2 + (x1 - 0.4)^2)` (l. 219-220, `reward_scale=0.1`).
* Initial states: both levels uniform on [0, 0.1] (`init=(0.0, 0.1)`, l. 351, 367).
* Episode length T = 1500 (l. 365).  Workspace: levels in [-0.5, 0.5] (`box=0.5`); leaving it costs 50.
* Goal set: max(|x0 - 0.4|, |x1 - 0.4|) <= 0.05 (l. 332-336); goal distance = that max - 0.05, floored (l. 338-339).
* Fallback region: d <= d* = 0.05, plus every state with a level >= 0.45 (`s0_level`, l. 326-330).
* Nominal policy: the PD of `TwoTank.nominal_action` (l. 230-243; p = 6.5, d = 2) capped at
  `fb_umax = 0.35` (l. 358-359), then clipped to [0, 1].

## Omnibot (`omnibot`)

* Code: `envs/goal_tasks.py` `omnibot_goal` (l. 215-236), `OmnibotGoalTask` (l. 135-149);
  system `envs/systems.py` `Omnibot` (l. 314-347).  Preset: `env="omnibot_g"`,
  `env_kw=dict(dt=0.01, umax=10, init=10, n_steps=2000, nom_gain=0.5, reward_scale=0.0015, s0_radius=1, box=20, fail_penalty=50)`.
* Dynamics: kinematic point, dx/dt = u, u in [-10, 10]^2; dt = 0.01, 10 Euler substeps.
* Observation: (x, y).
* Reward: `-0.0015 * 10 (x^2 + y^2)` = `-0.015 (x^2 + y^2)` (`Omnibot.cost`, l. 337-338).
* Initial states: uniform on [-10, 10]^2.  Episode length T = 2000.  Workspace [-20, 20]^2, failure penalty 50.
* Goal set: ||(x, y)|| <= 0.2 (`goal_radius`, l. 137-140); goal distance ||(x, y)|| - 0.2, floored (l. 142-143).
* Fallback region: d <= d* = 1.
* Nominal policy: u = -0.5 (x, y) (`Omnibot.nominal_action`, l. 346-347), clipped.

## Lander (`lander`)

* Code: `envs/goal_tasks.py` `lander_goal` (l. 239-316), `LanderGoalTask` (l. 152-212);
  system `envs/systems.py` `LunarLander` (l. 353-469).  Preset `env="lander_g"` with
  `nominal="thrust", climb=False, umax_l=30, umax_t=25, reward_scale=0.04, fail_penalty=100, x_weight=0, y_weight=1.0, n_steps=2000, s0_radius=0.5, s0_tau=0.5, s0_max_climb=1.5, s0_max_rate=2.0, s0_brake_acc=0.7, v_land=1.0, v_desc_gain=0.5, angle_pd_high=[10, 20], s0_max_angle=1.5, th_weight=30, k_vy=1.0, nom_x_pd=[3, 15]`.
* Dynamics (`LunarLander.dynamics`, l. 419-447): state (x, y, theta, vx, vy, omega), mass 10, inertia 3,
  gravity 1.625, supports at body coordinates (+-1, -1); action (lateral force, thrust) in [-30, 30] x [-25, 25];
  in flight `dvx = (F_l cos - F_t sin)/10`, `dvy = (F_l sin + F_t cos)/10 - 1.625`, `domega = 4 F_l / 3`
  (`torque_arm = 4`); forces cut once a support touches the ground, the body then tips about it as a
  pendulum; frozen when both supports or the centre touch the ground.  dt = 0.01, 10 Euler substeps.
* Observation: the state minus (0, 1, 0, 0, 0, 0).
* Reward (`_Lander.cost`, l. 271-276): `-0.04 ((y - 1)^2 + 30 wrap(theta)^2 + 0.1 (vx^2 + vy^2) + 0.1 omega^2)`
  (x weight 0: land anywhere).
* Initial states: x in [-5, 5], y in [2, 6], theta in [-2 pi/3, 2 pi/3] uniformly, zero rates (l. 306-308).
* Episode length T = 2000.  Termination (`LanderGoalTask.terminal`, l. 207-212): landed or crashed
  (frozen), or out of the workspace |x| <= 10, -1 <= y <= 20; every termination except a successful
  landing costs 100.
* Goal set: both supports on the ground, y > 0 and |wrap(theta)| <= 0.2 (l. 165-168).
* Goal distance (l. 190-196): `max(0, y - 1 - 0.5 max(-vy, 0) - max(-vy, 0)^2 / (2 * 0.7))`.
* Fallback region: d <= d* = 0.5, plus |wrap(theta)| > 1.5, |omega| > 2 or vy > 1.5 (l. 177-186).
* Nominal policy (`_Lander.nominal_action`, l. 278-299, mode "thrust"): attitude wrapped first;
  lateral force `-(kp theta + kd omega - cos^2(theta) (3 x + 15 vx))` with (kp, kd) = (80, 20) when
  y - 1 <= 2 and (10, 20) above; thrust `10 (1.625 + (v_ref - vy)) / max(cos theta, 0.3)` with
  `v_ref = -(1 + 0.5 max(y - 2, 0))`, zero when cos theta <= 0.3, clipped to [0, 25]; no climb mode.

## Contaminated-zone AUV (`auv`)

* Code: `envs/auv_goal.py` `AUVGoalTask` (l. 26-102); physics and reward `envs/auv.py` `AUV` (l. 43-150).
  Preset: `env="auv_g"`, `env_kw=dict(kp_y=0.22, x_gate_y=2.6, s0_radius=0.16)`.
* Dynamics (`AUV._physics`, l. 87-110): state (x, y, theta, vx, vy, omega), body-frame thrusts
  (F_long, F_lat) in [-1, 1] x [-0.5, 0.5]; mass 1, inertia 0.1, quadratic drag 0.05 ||v|| v, gravity 0.5,
  `domega = 0.2 F_lat / 0.1`; semi-implicit Euler, dt = 0.02; walls |x| = 2.5, bottom y = 0 and surface
  y = 4 remove the outward velocity.  On success the velocities are set to zero (`auv_goal.py` l. 65).
* Observation: (x, y, cos theta, sin theta, vx, vy, omega).
* Reward, after the transition (`AUV.reward`, l. 75-84): `-0.25 (y - 4)^2 - 0.25 x^2 - 0.05 vx^2 - 0.05 vy^2 - 0.01 omega^2 - 5 * 1[C]`,
  contaminated zone C = {x / 0.81 + (y - 2)^2 / 0.36 <= 1} (`in_high_cost_area`, l. 66-69; x enters linearly, as in the original code).
* Initial states: x in [-1.25, 1.25], y in [0, 4/3], theta in [9 pi/20, 11 pi/20], vx, vy, omega in [-0.2, 0.2] (l. 50-51).
* Episode length T = 1500; no failure (the flag records a visit to C).
* Goal set: |x| <= 0.4, y >= 4 (`in_hole`, l. 62-64); goal distance = Euclidean distance to it (l. 78-79).
* Fallback region: d <= d* = 0.16.
* Nominal policy (`AUVGoalTask.fallback`, l. 70-76): `f_y = 0.5 + 0.22 (4.1 - y) - 1.2 vy`;
  `f_x = -1.5 x - 0.8 vx` above y = 2.6, else `-0.8 vx`; rotated into the body frame and clipped.

## Treasure-collecting robot (`3wrobot`)

* Code: `envs/robot_nav.py` `RobotNavCatch` (l. 56-166), built as `robot_nav_pen0.1`
  (`envs/tasks.py` l. 187-188: `post_catch_penalty = 0.1`).  Preset: `env="robot_nav_pen0.1"`, no options,
  `horizon=None` (T_ref = T = 1000), `nu_eta=None` (nu_bar = 0.01).
* Dynamics (`transition`, l. 115-133): unicycle at speed 0.15 in the unit square (position clipped),
  heading rate in [-pi, pi], dt = 0.05; the treasure (radius 0.05) drifts at speed <= 0.12 with Gaussian
  velocity noise of std 0.03 per component and bounces off the walls (l. 102-113).
* Observation (9): robot (x, y), (cos, sin) of the heading, exit (0, 0.5), treasure (x, y, radius); the radius is 0 after the catch.
* Reward: before the catch `-d - 0.2 |e| / pi` (distance and heading error to the treasure), +50 at the catch
  (robot within max(0.05, 0.08) = 0.08 of its centre), then -0.1 per step after the catch (l. 124-129).
* Initial states (l. 85-100): robot x in [0.7, 0.9], y in [0.1, 0.9], heading pi; treasure centre uniform
  in [0.15, 0.85] x [0.05, 0.95] (rejection-sampled away from the robot), velocity 0.12 in a uniform direction.
* Episode length T = 1000; terminates when the robot reaches the exit.
* Goal set: ||(x, y) - (0, 0.5)|| <= 0.05; goal distance = that distance - 0.05, floored (`kappa_dist`, l. 160-162).
* Fallback region: empty (no `in_fallback_region`).  Ceiling Q_bar = 50 (`q_upper`, l. 154).
* Nominal policy (`fallback`, l. 143-148): turn towards the exit, `omega = clip(wrap(bearing - heading), -pi, pi)`; ignores the treasure.

## Nominal-policy smoke test

`make smoke` (or `cd code && uv run python release/nominal.py --episodes 20`) rolls out pi_0 alone on each task
(CPU) and prints the mean return and the goal-reaching rate; `make nominal` reproduces
`data/results/final/figures/nominal.json` (500 episodes, the last row of Table 3).  Sample output (CPU,
20 episodes, key 12345):

```
task       env                    T episodes     return goal rate
pendulum   pendulum_g          1002       20    -785.30      1.00
cartpole   cartpole_g          1000       20    -371.08      1.00
2tank      2tank_g             1500       20     -35.33      1.00
omnibot    omnibot_g           2000       20     -89.14      1.00
lander     lander_g            2000       20    -187.62      1.00
auv        auv_g               1500       20    -972.44      1.00
3wrobot    robot_nav_pen0.1    1000       20     -41.58      1.00
```

With 500 episodes the values are identical (byte for byte) to the stored `nominal.json`.

## Cross-check against the paper's appendix

The appendix text (`input/final/environments.tex` of the manuscript) and Table 5 agree with the code on
every parameter listed above.  Points to be aware of:

1. **Pendulum T_ref.**  `presets.py`, every recorded pendulum run (`FN8_{td3,sac,ppo}_pendulum/meta.json`)
   and Table 5 use T_ref = 1000 (lambda = 0.99734).
2. **Two-tank state order.**  The code orders the state (h_2, h_1) (inflow tank first); the appendix says so.
3. **AUV contaminated zone.**  The membership test is linear in x, `x / 0.81 + (y - 2)^2 / 0.36 <= 1`, in the
   code and in the appendix alike (it is not an ellipse); this is inherited from the original environment.
4. **Lander nominal policy.**  The code wraps the attitude before the PD; the appendix formula writes theta.
   The thrust is clipped to [0, 25] by the policy itself, while the action space allows [-25, 25].
   The appendix claim "from 10 000 initial states, it lands in every episode" was not re-run here; 500 and 20
   episodes give a goal-reaching rate of 1.00.
5. **Robot goal distance.**  The appendix calls it "the distance to the goal set"; the code subtracts the
   success radius 0.05 (distance to the disk, not to its centre).  Both readings coincide if "it" is G.
6. **CartPole goal set.**  Strict inequalities (`<`) in the code; the appendix also uses `<`.
