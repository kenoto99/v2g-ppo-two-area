"""Vehicle-level validation of the aggregate fleet model.

Every controller is run in closed loop on the 30 test days with the vehicle-level plant
(v2g/fleet.py): 300 heterogeneous vehicles per feeder replace the aggregate battery,
the controller keeps the aggregate interface. For each controller the script records
  * the daily performance cost and the voltage, frequency and energy metrics with the
    vehicle-level plant, next to the aggregate-plant values of the same controller;
  * the deliverable reserve: the share of area-hours in which the vehicle-level
    headroom falls short of the committed reserve, and the ratio deliverable/committed,
    overall and in the evening peak (17-22 h) and in the hours with the lowest fleet SoC;
  * the set-point shortfall (MWh/day) and the vehicle-level unmet trip energy, the
    latter also for uncontrolled charging as the baseline of the SoC dispersion itself.
Three fleet draws (fleet_seed 0-2) are used for every day, with two allocation rules: departure-aware
(the default; the energy of every vehicle's next trip is protected and vehicles that leave within the
hour give no upward reserve) and naive (only vehicles that leave within the hour are protected).
Usage: python scripts/vehicle_level.py   (writes results/eval/vehicle_level.json)
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v2g.env import V2GTwoAreaEnv
from v2g.fleet import VehicleLevelEnv
from v2g.controllers import Uncontrolled, RuleBased, DayAheadOpt, JMPC
from v2g.evaluate import rollout, daily_metrics
from v2g.profiles import sample_scenario

N_TEST, N_FLEET = 30, 3
rt = np.random.default_rng(2026)
SCS = [sample_scenario(rt, "test") for _ in range(N_TEST)]
EVENING = set(range(17, 23))


def run(controller=None, model=None, tanh_action=False, allocation="departure_aware"):
    days = []
    for fs in range(N_FLEET):
        env = VehicleLevelEnv(scenario_list=SCS, fleet_seed=fs, allocation=allocation)
        for k in range(N_TEST):
            rows = rollout(env, controller, model, tanh_action=tanh_action)
            m = daily_metrics(rows, env); m.pop("hourly", None)
            ru = np.array([r["reserve_up_mw_area"] for r in rows]); rud = np.array([r["reserve_up_del_mw_area"] for r in rows])
            rd = np.array([r["reserve_dn_mw_area"] for r in rows]); rdd = np.array([r["reserve_dn_del_mw_area"] for r in rows])
            hrs = np.array([r["hour"] for r in rows])
            soc = np.array([r["soc"] for r in rows])
            ps = np.array([r["p_set_mw"] for r in rows]); pa = np.array([r["p_act_mw"] for r in rows])
            com = ru > 0.5
            ratio = np.where(com, np.minimum(rud / np.maximum(ru, 1e-9), 1.0), np.nan)
            ev = np.isin(hrs, list(EVENING))[:, None] & com
            low = (soc <= np.quantile(soc, 0.25)) & com
            m.update(dict(
                fleet_seed=fs,
                up_short_frac=float(np.mean(rud[com] < ru[com] - 1e-6)) if com.any() else np.nan,
                dn_short_frac=float(np.mean(rdd[rd > 0.5] < rd[rd > 0.5] - 1e-6)) if (rd > 0.5).any() else np.nan,
                up_ratio_mean=float(np.nanmean(ratio)) if com.any() else np.nan,
                up_ratio_evening=float(np.nanmean(ratio[ev])) if ev.any() else np.nan,
                up_ratio_lowsoc=float(np.nanmean(ratio[low])) if low.any() else np.nan,
                up_ratio_min=float(np.nanmin(ratio)) if com.any() else np.nan,
                dn_ratio_mean=float(np.nanmean(np.where(rd > 0.5, np.minimum(rdd / np.maximum(rd, 1e-9), 1.0), np.nan))) if (rd > 0.5).any() else np.nan,
                up_short_mw_mean=float(np.mean(np.maximum(ru - rud, 0.0))),
                up_committed_mean_mw=float(ru.sum(axis=1).mean()), up_delivered_mean_mw=float(np.minimum(ru, rud).sum(axis=1).mean()),
                setpoint_short_mwh=float(np.abs(ps - pa).sum() * env.c["n_feeders"]),
                setpoint_short_frac=float(np.abs(ps - pa).sum() / max(np.abs(ps).sum(), 1e-9)),
                trip_unmet_mwh=float(env.veh["unmet_kwh"].sum() / 1e3 * env.c["n_feeders"]),
                trip_unmet_kwh_per_feeder=float(env.veh["unmet_kwh"].sum()),
                soc_sd_mean=float(np.mean([r["soc_sd"] for r in rows])),
                soc_p10_min=float(np.min([r["soc_p10"] for r in rows])),
            ))
            days.append(m)
    return days


def agg(controller=None, model=None, tanh_action=False):
    env = V2GTwoAreaEnv(scenario_list=SCS)
    out = []
    for k in range(N_TEST):
        m = daily_metrics(rollout(env, controller, model, tanh_action=tanh_action), env); m.pop("hourly", None); out.append(m)
    return out


if __name__ == "__main__":
    os.makedirs("results/eval", exist_ok=True)
    res = {}
    for name, C in [("UC", Uncontrolled()), ("RB", RuleBased()), ("DAO", DayAheadOpt(maxiter=20)), ("JMPC", JMPC())]:
        res[name] = dict(vehicle=run(C), naive=run(C, allocation="naive"), aggregate=agg(C))
        v = res[name]["vehicle"]
        print(name, "veh cost", round(-10 * np.mean([d["reward"] for d in v]), 1), "agg cost", round(-10 * np.mean([d["reward"] for d in res[name]["aggregate"]]), 1),
              "up_short", round(np.nanmean([d["up_short_frac"] for d in v]), 3), "ratio ev", round(np.nanmean([d["up_ratio_evening"] for d in v]), 3),
              "trip unmet", round(np.mean([d["trip_unmet_mwh"] for d in v]), 2), flush=True)
    from stable_baselines3 import PPO
    res["PPO_seeds"] = []
    for d in sorted(glob.glob("results/ppo_main_s*")):
        m = PPO.load(f"{d}/best_model.zip", device="cpu")
        r_ = dict(vehicle=run(model=m), naive=run(model=m, allocation="naive"), aggregate=agg(model=m))
        res["PPO_seeds"].append(r_)
        v = r_["vehicle"]
        print(os.path.basename(d), "veh cost", round(-10 * np.mean([x["reward"] for x in v]), 1), "agg cost", round(-10 * np.mean([x["reward"] for x in r_["aggregate"]]), 1),
              "up_short", round(np.nanmean([x["up_short_frac"] for x in v]), 3), "ratio ev", round(np.nanmean([x["up_ratio_evening"] for x in v]), 3),
              "trip unmet", round(np.mean([x["trip_unmet_mwh"] for x in v]), 2), flush=True)
    json.dump(res, open("results/eval/vehicle_level.json", "w"))
