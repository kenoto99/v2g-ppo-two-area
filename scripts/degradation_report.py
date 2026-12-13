"""Battery degradation accounting for every evaluated controller (post-processing of the
per-day evaluation records): equivalent full cycles split into scheduled and regulation
throughput, and the semi-empirical fade increment of v2g/degradation.py.
Usage: python scripts/degradation_report.py   (writes results/eval/degradation.json)"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v2g.degradation import day_degradation
from v2g.env import DEFAULT

E_CAP = DEFAULT["n_ev"] * DEFAULT["battery_kwh"] / 1e3
NF = DEFAULT["n_feeders"]


def per_file(path):
    d = json.load(open(path))
    out = {}
    for split in ("test", "stress"):
        days = []
        for m in d[split]:
            h = m["hourly"]
            soc = np.array(h["soc"]); g = np.array(h["reg_gross_mwh"]) / NF; p = np.array(h["p_area_mw"]) / NF
            recs = []
            for i in range(2):   # end-of-hour SoC trajectory (24 values) of fleet i
                recs.append(day_degradation(soc[:, i], g[:, i], E_CAP, p[:, i]))
            days.append({k: float(np.mean([r[k] for r in recs])) if k not in ("efc", "efc_sched", "efc_reg") else float(np.sum([r[k] for r in recs]))
                         for k in recs[0]})
        out[split] = days
    return out


if __name__ == "__main__":
    res = {}
    for name in ("UC", "RB", "DAO", "JDAO", "JMPC"):
        if os.path.exists(f"results/eval/{name}.json"):
            res[name] = per_file(f"results/eval/{name}.json")
    res["PPO_seeds"] = [per_file(f) for f in sorted(glob.glob("results/eval/ppo_main_s*.json"))]
    json.dump(res, open("results/eval/degradation.json", "w"))
    for name in ("UC", "RB", "DAO", "JDAO", "JMPC"):
        if name in res:
            t = res[name]["test"]
            print(name, {k: round(float(np.mean([d[k] for d in t])), 4) for k in ("efc_sched", "efc_reg", "fade_upct", "fade_cyc_upct", "fade_reg_upct", "fade_ratio_to_calendar", "dod_max")})
    t = [d for s_ in res["PPO_seeds"] for d in s_["test"]]
    print("PPO", {k: round(float(np.mean([d[k] for d in t])), 4) for k in ("efc_sched", "efc_reg", "fade_upct", "fade_cyc_upct", "fade_reg_upct", "fade_ratio_to_calendar", "dod_max")})
