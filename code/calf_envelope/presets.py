"""Final configuration of the seven tasks of the paper (Section IV and Table of the appendix).

Each preset fixes the task (environment and its options: goal set, nominal policy
``pi_0``, fallback region ``S_0``), the reference horizon ``T_ref`` of the relaxation, and
the decision-rule parameters computed by the rules of Section III-F:

* ``nu_eta = 1``: ``nu_bar`` is the one-step reward range over ``S_0 x A``
  (``env.reward_range_s0()``); without ``S_0`` (3wrobot) ``nu_bar = 0.01``;
* ``kappa_low = (k_low, 2)``, ``kappa_up = (k_up, 1/2)`` from ``scripts/kappa_calibrate.py``
  and ``scripts/kappa_choose.py``; ``k_up`` depends on the ceiling ``Q_bar`` of the learner,
  so SAC has its own value (``alpha = 0.2``; ``alpha = None``: tuned temperature,
  calibrated at the initial temperature 1, the smallest possible ``alpha_hat``).

``agent_kwargs(task, algo, alpha)`` returns the agent options, ``task_kwargs(task)`` the
environment options.
"""

from __future__ import annotations

PRESETS = {
    "pendulum": dict(
        env="pendulum_g", horizon=1000, nu_eta=1.0,
        env_kw=dict(s0_radius=0.2),
        k_low=0.5335, k_up=1068.0, k_up_sac={0.2: 1068.0, None: 1068.0},
    ),
    "cartpole": dict(
        env="cartpole_g", horizon=172, nu_eta=1.0,
        env_kw=dict(s0_radius=1.0),
        k_low=7.253e-06, k_up=672.5, k_up_sac={0.2: 706.9, None: 844.5},
    ),
    "2tank": dict(
        env="2tank_g", horizon=540, nu_eta=1.0,
        env_kw=dict(fb_umax=0.35, s0_radius=0.05, box=0.5, s0_level=0.45),
        k_low=1.439, k_up=65.72, k_up_sac={0.2: 65.72, None: 65.72},
    ),
    "omnibot": dict(
        env="omnibot_g", horizon=700, nu_eta=1.0,
        env_kw=dict(dt=0.01, umax=10, init=10, n_steps=2000, nom_gain=0.5, reward_scale=0.0015, s0_radius=1,
                    box=20, fail_penalty=50),
        k_low=0.01541, k_up=87.97, k_up_sac={0.2: 239.4, None: 1188.0},
    ),
    "lander": dict(
        env="lander_g", horizon=320, nu_eta=1.0,
        env_kw=dict(nominal="thrust", climb=False, umax_l=30, umax_t=25, reward_scale=0.04, fail_penalty=100,
                    x_weight=0, y_weight=1.0, n_steps=2000, s0_radius=0.5, s0_tau=0.5, s0_max_climb=1.5,
                    s0_max_rate=2.0, s0_brake_acc=0.7, v_land=1.0, v_desc_gain=0.5, angle_pd_high=[10, 20],
                    s0_max_angle=1.5, th_weight=30, k_vy=1.0, nom_x_pd=[3, 15]),
        k_low=0.04001, k_up=249.5, k_up_sac={0.2: 629.8, None: 2447.0},
    ),
    "auv": dict(
        env="auv_g", horizon=881, nu_eta=1.0,
        env_kw=dict(kp_y=0.22, x_gate_y=2.6, s0_radius=0.16),
        k_low=0.2495, k_up=865.5, k_up_sac={0.2: 888.5, None: 980.3},
    ),
    "3wrobot": dict(
        env="robot_nav_pen0.1", horizon=None, nu_eta=None,
        env_kw=dict(),
        k_low=0.08767, k_up=542.8, k_up_sac={0.2: 866.3, None: 2168.0},
    ),
}

TASKS = list(PRESETS)
SAC_ALPHA = 0.2  # temperature of the main SAC runs


def task_kwargs(task: str) -> dict:
    return dict(PRESETS[task]["env_kw"])


def agent_kwargs(task: str, algo: str, alpha: float | None = SAC_ALPHA) -> dict:
    """Decision-rule options of the agent config (``nu`` is set by the runner from ``nu_eta``)."""
    pr = PRESETS[task]
    if algo == "sac":
        if alpha not in pr["k_up_sac"]:
            raise KeyError(f"no k_up calibrated for SAC with alpha={alpha} on {task}; run scripts/kappa_choose.py")
        k_up = pr["k_up_sac"][alpha]
        kw = dict(alpha=alpha)  # None: tuned temperature
    else:
        k_up, kw = pr["k_up"], {}
    return dict(kw, kappa_low=(pr["k_low"], 2.0), kappa_up=(k_up, 0.5))
