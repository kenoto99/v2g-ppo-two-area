"""Robustness of the trained policies and of the model-based benchmark to conditions that
were not part of training: forecast errors, unexpected departures, communication delay in
the droop path, and variations of inertia, damping, governor/turbine and converter time
constants. All perturbations act on the plant only; PPO uses its trained weights and JMPC
plans with the nominal model (nominal_model=True) and the forecast copy of the scenario.
Usage: python scripts/robustness.py   (writes results/eval/robustness.json)
"""
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v2g.env import V2GTwoAreaEnv
from v2g.controllers import RuleBased, JMPC
from v2g.evaluate import rollout, daily_metrics
from v2g.profiles import sample_scenario

N_TEST = 30
rt = np.random.default_rng(2026)
SCS = [sample_scenario(rt, "test") for _ in range(N_TEST)]
CASES = {
    "nominal": {},
    "forecast_mod": dict(forecast_err=(0.05, 0.15, 0.10)),
    "forecast_large": dict(forecast_err=(0.10, 0.30, 0.20)),
    "departure": dict(departure_shock=0.15),
    "delay_0.5s": dict(lfc=dict(delay_s=0.5)),
    "delay_1.0s": dict(lfc=dict(delay_s=1.0)),
    "inertia_0.7": dict(inertia_scale=0.7),
    "inertia_1.3": dict(inertia_scale=1.3),
    "damping_0.7": dict(lfc=dict(D=(0.7, 0.7))),
    "governor_slow": dict(lfc=dict(Tg=(0.104, 0.13), Tt=(0.52, 0.585))),
    "converter_0.5s": dict(lfc=dict(Tev=0.5)),
    "delta_unobserved": dict(obs_dist_scale=False),
    "combined": dict(forecast_err=(0.05, 0.15, 0.10), departure_shock=0.10, lfc=dict(delay_s=0.5, Tev=0.3), inertia_scale=0.8),
    # the same delays with the droop gain capped at K_max = 25 MW s/Hz / tau (scripts/droop_stability.py);
    # without the cap the delayed droop loop itself oscillates whenever the committed reserve is large
    "delay_0.5s_capped": dict(lfc=dict(delay_s=0.5, kev_max_mw_per_hz=50.0)),
    "delay_1.0s_capped": dict(lfc=dict(delay_s=1.0, kev_max_mw_per_hz=25.0)),
    "combined_capped": dict(forecast_err=(0.05, 0.15, 0.10), departure_shock=0.10, lfc=dict(delay_s=0.5, Tev=0.3, kev_max_mw_per_hz=50.0), inertia_scale=0.8),
}
KEYS = ("reward", "uv_pu_h", "ov_pu_h", "viol_hours", "nadir_mean_hz", "nadir_max_hz", "soc_def_pct", "unmet_mwh",
        "req_short_max_mwh", "reserve_up_mean_mw", "reserve_dn_mean_mw", "throughput_mwh", "vmin_day")


def ev(cfg, controller=None, model=None):
    env = V2GTwoAreaEnv(cfg=cfg, scenario_list=SCS)
    out = []
    for k in range(N_TEST):
        m = daily_metrics(rollout(env, controller, model), env)
        out.append({k_: m[k_] for k_ in KEYS})
    return out


if __name__ == "__main__":
    from stable_baselines3 import PPO
    models = [PPO.load(f"{d}/best_model.zip", device="cpu") for d in sorted(glob.glob("results/ppo_main_s*"))]
    res = {}
    only = sys.argv[1:]          # optional: run only the named cases and merge into the existing file
    if only and os.path.exists("results/eval/robustness.json"):
        res = json.load(open("results/eval/robustness.json"))
    for name, cfg in CASES.items():
        if only and name not in only:
            continue
        t0 = time.time()
        r = dict(cfg=cfg, RB=ev(cfg, RuleBased()), JMPC=ev(cfg, JMPC(nominal_model=True)),
                 PPO_seeds=[ev(cfg, model=m) for m in models])
        res[name] = r
        print(name, "RB", round(-10 * np.mean([d["reward"] for d in r["RB"]]), 1), "JMPC", round(-10 * np.mean([d["reward"] for d in r["JMPC"]]), 1),
              "PPO", round(-10 * np.mean([d["reward"] for s_ in r["PPO_seeds"] for d in s_]), 1), f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open("results/eval/robustness.json", "w"))
