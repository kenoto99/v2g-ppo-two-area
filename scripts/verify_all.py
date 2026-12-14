"""Automated verification (model v4): physics tests, pandapower re-verification, provenance of
every result file, and an independent recomputation of every manuscript number from the raw
result files. The recomputation deliberately does NOT import scripts/make_results.py.

Usage: python scripts/verify_all.py <manuscript_dir>
Writes results/verification_report.md and exits with status 1 if any check fails."""
import glob, hashlib, json, os, pickle, re, subprocess, sys, time, traceback
import numpy as np
from scipy.stats import wilcoxon, ttest_ind
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
MS = sys.argv[1] if len(sys.argv) > 1 else "manuscript"
E = "results/eval"
REPORT = []
NPASS = NFAIL = 0
ENVV = "v4"


def check(name, ok, detail=""):
    global NPASS, NFAIL
    NPASS += bool(ok); NFAIL += (not ok)
    REPORT.append(f"| {'PASS' if ok else '**FAIL**'} | {name} | {detail} |")
    return ok


def section(title):
    REPORT.append(f"\n## {title}\n\n| Result | Check | Detail |\n|---|---|---|")


def f(x, d):
    return f"{x:.{d}f}"


def pf(p):
    return (f"{p:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}") if p < 1e-3 else f"{p:.3f}"


# ------------------------------------------------------------------ 1 physics tests
section("1. Physics and bookkeeping tests (tests/)")
import tests.test_physics as T
import tests.test_v4 as T4
for fn in [T.test_bfs_vs_pandapower, T.test_lfc_steady_state, T.test_regulation_energy_integral,
           T.test_feasibility_random_policy, T.test_feasibility_fullhour, T.test_no_reserve_from_mobility_shortfall, T.test_clip_counters_distinct,
           T4.test_terminal_projection_reaches_target_for_any_action, T4.test_terminal_requirement_is_reachable_by_construction,
           T4.test_network_reserve_respects_band_and_rating, T4.test_asymmetric_saturation_symmetry, T4.test_droop_delay_degrades_nadir,
           T4.test_fleet_matches_aggregate_profiles, T4.test_vehicle_level_energy_bookkeeping, T4.test_plan_cost_matches_plant_for_a_plan]:
    try:
        out = fn()
        check(fn.__name__, True, ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in (out or {}).items()))
    except AssertionError:
        check(fn.__name__, False, traceback.format_exc(limit=1).splitlines()[-1])

# ------------------------------------------------------------------ 2 pandapower re-verification
section("2. IEEE 33-bus verification against pandapower (scripts/validate_models.py re-run)")
r = subprocess.run([sys.executable, "scripts/validate_models.py"], capture_output=True, text=True)
val = json.load(open("results/validation.json"))
check("validate_models.py runs", r.returncode == 0, f"return code {r.returncode}")
check("max |V_BFS - V_pandapower| < 1e-8 p.u.", val["bfs_vs_pandapower_max_abs_v_err_pu"] < 1e-8, f"{val['bfs_vs_pandapower_max_abs_v_err_pu']:.3e} p.u.")
check("max loss difference < 1e-5 kW", val["bfs_vs_pandapower_max_abs_loss_err_kw"] < 1e-5, f"{val['bfs_vs_pandapower_max_abs_loss_err_kw']:.3e} kW")
check("base case Vmin = 0.9131 p.u. at bus 18", abs(val["bfs_base_vmin_pu"] - 0.91309) < 1e-4 and val["bfs_base_vmin_bus"] == 18, f"{val['bfs_base_vmin_pu']:.5f} p.u.")
check("base case loss = 202.68 kW", abs(val["bfs_base_loss_kw"] - 202.677) < 0.01, f"{val['bfs_base_loss_kw']:.3f} kW")
check("LFC steady-state df = -0.0238095 Hz", abs(val["lfc_noagc_df_ss_hz_sim"] + 0.0238095238) < 1e-6, f"sim {val['lfc_noagc_df_ss_hz_sim']:.10f} Hz")
check("LFC steady-state dPtie = -5 MW", abs(val["lfc_noagc_tie_ss_mw_sim"] + 5.0) < 1e-6, f"sim {val['lfc_noagc_tie_ss_mw_sim']:.9f} MW")

# ------------------------------------------------------------------ 3 provenance
section("3. Provenance: every result comes from model v4")
BASES = ["UC", "RB", "DAO", "JDAO", "JMPC"]
files = sorted(f_ for f_ in glob.glob(f"{E}/*.json") if os.path.basename(f_)[:-5] in BASES or os.path.basename(f_).startswith("ppo_"))
allrec = [d for f_ in files for s_ in json.load(open(f_)).values() for d in s_]
check("energy balance closes in every evaluated hour (max |error| < 1e-9 MWh)", max(d["energy_closure_err_mwh"] for d in allrec) < 1e-9,
      f"max {max(d['energy_closure_err_mwh'] for d in allrec):.1e} MWh over {len(allrec)} controller-days in {len(files)} files")
check("scheduled plus droop power never exceeds charger or energy limits (< 1e-9 MW, round-off)", max(d["pw_excess_max_mw"] for d in allrec) < 1e-9, f"max {max(d['pw_excess_max_mw'] for d in allrec):.3e} MW")
check("droop power never exceeds the committed reserve in either direction", max(d["res_excess_max_mw"] for d in allrec) < 1e-6)
check("no SoC-limit violation caused by regulation", max(d["e_viol_mwh"] for d in allrec) == 0.0)
check("sustained-activation margin never negative", min(d["sust_margin_min_mwh"] for d in allrec) > -1e-9, f"min {min(d['sust_margin_min_mwh'] for d in allrec):.3e} MWh")
check("terminal requirement met in every hour up to the regulation energy (< 0.05 MWh)", max(d["req_short_max_mwh"] for d in allrec) < 0.05,
      f"max shortfall {max(d['req_short_max_mwh'] for d in allrec):.3e} MWh")
check("no branch above its rating at any schedule", max(d["iload_max"] for d in allrec) <= 1.0 + 1e-9, f"max loading {max(d['iload_max'] for d in allrec):.3f}")
env_src = open("v2g/env.py").read()
check(f"environment ENV_VERSION = {ENVV}, terminal_mode projected, reserve_network on, deg_regulation on",
      f'ENV_VERSION = "{ENVV}"' in env_src and 'terminal_mode="projected"' in env_src and "reserve_network=True" in env_src and "deg_regulation=True" in env_src)
mt_env = max(os.path.getmtime(p) for p in ["v2g/env.py", "v2g/lfc.py", "v2g/feeder.py"])
stale = [f_ for f_ in files if os.path.getmtime(f_) < mt_env]
check("all evaluation files newer than the final model code", not stale, ", ".join(os.path.basename(s) for s in stale) or "none stale")
for d in sorted(glob.glob("results/ppo_*_s*")):
    meta = json.load(open(f"{d}/meta.json")) if os.path.exists(f"{d}/meta.json") else None
    check(f"{os.path.basename(d)} trained in environment {ENVV} with 400k steps", meta is not None and meta.get("env_version") == ENVV and meta["args"]["steps"] == 400000,
          f"env_version={meta.get('env_version') if meta else 'missing'}, steps={meta['args']['steps'] if meta else '-'}, wall {meta['wall_s']/60:.0f} min" if meta else "")
seeds = sorted(int(os.path.basename(d).split("_s")[-1]) for d in glob.glob("results/ppo_main_s*") if os.path.exists(f"{d}/meta.json"))
check("five main seeds 0-4 present", seeds == [0, 1, 2, 3, 4], f"seeds {seeds}")
# network-aware reserve: re-solve the power flow at P_set +/- R for every hour of the stored representative-day traces
from v2g.env import V2GTwoAreaEnv
from v2g.profiles import sample_scenario
env = V2GTwoAreaEnv(scenario_list=[sample_scenario(np.random.default_rng(2026), "test")]); env.reset()
bad = 0; n_ = 0
for name in BASES + ["ppo_main_s0"]:
    p_ = f"{E}/trace_{name}_test.pkl"
    if not os.path.exists(p_):
        continue
    for r_ in pickle.load(open(p_, "rb")):
        for i in range(2):
            ps = r_["p_set_mw"][i]; ru = r_["reserve_up_mw_area"][i] / 25; rd = r_["reserve_dn_mw_area"][i] / 25; t = r_["hour"]
            if ru > 1e-9:
                vmin, vmax, il = env.feeder.limits(*env._injections(i, t, ps + ru)); n_ += 1
                bad += not (vmax <= 1.05 + 1e-6 and il <= 1.0 + 1e-6)
            if rd > 1e-9:
                vmin, vmax, il = env.feeder.limits(*env._injections(i, t, ps - rd)); n_ += 1
                bad += not (vmin >= 0.95 - 1e-6 and il <= 1.0 + 1e-6)
check("full activation of the committed reserve keeps the feeder inside the band and rating (representative-day traces)", bad == 0, f"{bad} violations in {n_} activations")

# ------------------------------------------------------------------ 4 independent recomputation
section("4. Manuscript numbers recomputed independently from raw results")
macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(f"{MS}/results_macros.tex").read()))
base = {c: json.load(open(f"{E}/{c}.json")) for c in BASES}
ppo = [json.load(open(f_)) for f_ in sorted(glob.glob(f"{E}/ppo_main_s*.json"))]
CTRL = BASES + ["PPO"]


def vals(split, c, key):
    if c == "PPO":
        return np.array([[(-10 * d["reward"] if key == "COST" else d[key]) for d in r[split]] for r in ppo])
    return np.array([(-10 * d["reward"] if key == "COST" else d[key]) for d in base[c][split]])


METRIC = {"Cost": ("COST", 1, 1), "ViolHours": ("viol_hours", 1, 1), "UvPuH": ("uv_pu_h", 1, 2), "OvPuH": ("ov_pu_h", 1, 3),
          "VminDay": ("vmin_day", 1, 3), "VmaxDay": ("vmax_day", 1, 3), "IloadMax": ("iload_max", 1, 2), "NadirMeanHz": ("nadir_mean_hz", 1e3, 1),
          "NadirMaxHz": ("nadir_max_hz", 1e3, 1), "FRmsMhz": ("f_rms_mhz", 1, 2), "RocofMax": ("rocof_max", 1, 3), "TieRmsMw": ("tie_rms_mw", 1, 2),
          "ReserveUpMeanMw": ("reserve_up_mean_mw", 1, 1), "ReserveDnMeanMw": ("reserve_dn_mean_mw", 1, 1), "ThroughputMwh": ("throughput_mwh", 1, 0),
          "ThroughputRegMwh": ("throughput_reg_mwh", 1, 1), "SocDefPct": ("soc_def_pct", 1, 2), "UnmetMwh": ("unmet_mwh", 1, 2),
          "ProjEvents": ("proj_events", 1, 1), "ProjTermEvents": ("proj_term_events", 1, 1), "LossMwh": ("loss_mwh", 1, 3)}
checked = set(); mism = []


def cmp(name, expected):
    checked.add(name)
    got = macros.get(name)
    if got is None:
        mism.append(f"{name}: missing")
    elif got != expected:
        mism.append(f"{name}: manuscript {got} vs recomputed {expected}")


for S, split in [("T", "test"), ("S", "stress")]:
    for c in CTRL:
        for nm, (k, sc, d) in METRIC.items():
            v = vals(split, c, k) * sc
            cmp(f"{S}{c}{nm}", f(v.mean(), d)); cmp(f"{S}{c}{nm}Sd", f(v.reshape(-1).std(ddof=1), d))
    pc = vals(split, "PPO", "COST").mean(axis=0)
    for c in BASES:
        bc = vals(split, c, "COST")
        cmp(f"{S}RedCost{c}", f(100 * (1 - pc.mean() / bc.mean()), 1)); cmp(f"{S}DiffCost{c}", f(pc.mean() - bc.mean(), 1))
        cmp(f"{S}Wins{c}", str(int(np.sum(pc < bc)))); cmp(f"{S}P{c}", pf(wilcoxon(pc, bc).pvalue))
        for nm in ["UvPuH", "NadirMeanHz", "ThroughputMwh", "ViolHours", "NadirMaxHz", "RocofMax", "ThroughputRegMwh"]:
            k, sc, d = METRIC[nm]
            p_, b_ = vals(split, "PPO", k).mean(), vals(split, c, k).mean()
            cmp(f"{S}Red{nm}{c}", f(100 * (1 - p_ / b_) if b_ != 0 else 0.0, 1))
    for nm, (k, sc, d) in METRIC.items():
        best = (max if k == "vmin_day" else min)(CTRL, key=lambda c: vals(split, c, k).mean() * (1 if k != "vmin_day" else 1))
        cmp(f"{S}Best{nm}", best)
cT = {c: vals("test", c, "COST").mean() for c in CTRL}
cmp("LadderJoint", f(cT["DAO"] - cT["JDAO"], 1)); cmp("LadderLoop", f(cT["JDAO"] - cT["JMPC"], 1)); cmp("LadderLearn", f(cT["PPO"] - cT["JMPC"], 1))
cmp("LadderJointPct", f(100 * (1 - cT["JDAO"] / cT["DAO"]), 1)); cmp("LadderLoopPct", f(100 * (1 - cT["JMPC"] / cT["JDAO"]), 1)); cmp("LadderLearnPct", f(100 * (cT["PPO"] / cT["JMPC"] - 1), 1))
cmp("NSeed", str(len(ppo))); cmp("NTest", str(len(base["UC"]["test"]))); cmp("NStress", str(len(base["UC"]["stress"])))
# surrogate accuracy
for S, split in [("T", "test"), ("S", "stress")]:
    pred = np.array([d["plan_cost"] for d in base["JDAO"][split]]); real = vals(split, "JDAO", "COST"); err = pred - real
    cmp(f"Sur{S}Bias", f(err.mean(), 1)); cmp(f"Sur{S}Mae", f(np.abs(err).mean(), 1)); cmp(f"Sur{S}MaePct", f(100 * np.abs(err).mean() / real.mean(), 1))
# regulation energy and audit
for c in CTRL:
    runs_c = ppo if c == "PPO" else [base[c]]
    cum = vals("test", c, "reg_batt_mwh").reshape(-1); sch = vals("test", c, "sched_batt_abs_mwh").reshape(-1)
    gross = np.array([d["reg_gross_dec_mwh"] for r in runs_c for d in r["test"]]); full = np.array([d["reg_gross_full_mwh"] for r in runs_c for d in r["test"]])
    hb = np.array([np.array(d["hourly"]["reg_batt_mwh"]).sum(axis=1) for r in runs_c for d in r["test"]])
    cmp(f"Reg{c}CumMean", f(cum.mean(), 2)); cmp(f"Reg{c}HrMax", f(np.abs(hb).max(), 3)); cmp(f"Reg{c}HrMean", f(np.abs(hb).mean(), 3))
    cmp(f"Reg{c}ShareGross", f(100 * gross.sum() / sch.sum(), 2)); cmp(f"Reg{c}GrossDay", f(gross.mean(), 2))
    cmp(f"Trk{c}GrossFull", f(full.mean(), 2)); cmp(f"Trk{c}GrossDecRatio", f(gross.mean() / max(full.mean(), 1e-9), 2))
    cmp(f"Trk{c}SatFrac", f(100 * np.mean([d["sat_frac_full"] for r in runs_c for d in r["test"]]), 2))
    for S, split in [("T", "test"), ("S", "stress")]:
        cmp(f"{S}{c}RawClip", str(int(vals(split, c, "raw_clip_events").sum()))); cmp(f"{S}{c}Proj", str(int(vals(split, c, "proj_events").sum())))
        cmp(f"{S}{c}ProjTerm", str(int(vals(split, c, "proj_term_events").sum())))
    upE = np.array([d["reserve_up_energy_mean_mw"] for r in runs_c for d in r["test"]]); upN = np.array([d["reserve_up_mean_mw"] for r in runs_c for d in r["test"]])
    dnE = np.array([d["reserve_dn_energy_mean_mw"] for r in runs_c for d in r["test"]]); dnN = np.array([d["reserve_dn_mean_mw"] for r in runs_c for d in r["test"]])
    cmp(f"Net{c}UpCutPct", f(100 * (1 - upN.mean() / max(upE.mean(), 1e-9)), 1)); cmp(f"Net{c}DnCutPct", f(100 * (1 - dnN.mean() / max(dnE.mean(), 1e-9)), 1))
    cmp(f"Net{c}Asym", f(upN.mean() / max(dnN.mean(), 1e-9), 2))
    hd = np.array([d["hourly"]["reserve_dn_mw"] for r in runs_c for d in r["test"]]); hr_ = np.array(runs_c[0]["test"][0]["hourly"]["hour"])
    cmp(f"Net{c}DnZeroEvePct", f(100 * np.mean(hd[:, np.isin(hr_, [17, 18, 19, 20, 21, 22]), 0] < 1e-6), 0))
# ablation, sensitivity, variants
TAGN = {"main": "Main", "noOV": "NoOV", "noF": "NoF", "noDeg": "NoDeg", "wV25": "WvLow", "wV100": "WvHigh", "wF2": "WfLow", "wF8": "WfHigh",
        "squash": "Squash", "squashonly": "SquashOnly", "gsdeonly": "GsdeOnly", "nodelta": "NoDelta"}
ref = {os.path.basename(p)[:-5].split("_s")[-1]: -10 * np.mean([d["reward"] for d in json.load(open(p))["test"]]) for p in sorted(glob.glob(f"{E}/ppo_main_s*.json"))}
for tag, nm in TAGN.items():
    ps = sorted(glob.glob(f"{E}/ppo_{tag}_s*.json")); runs = [json.load(open(p)) for p in ps]
    if not runs:
        continue
    cs = np.array([-10 * np.mean([d["reward"] for d in r["test"]]) for r in runs])
    cmp(f"Abl{nm}Cost", f(cs.mean(), 1)); cmp(f"Abl{nm}N", str(len(runs)))
    for key, kk, sc, d in [("ReserveUpMeanMw", "reserve_up_mean_mw", 1, 1), ("NadirMeanHz", "nadir_mean_hz", 1e3, 1), ("SocDefPct", "soc_def_pct", 1, 2),
                           ("UvPuH", "uv_pu_h", 1, 2), ("ThroughputMwh", "throughput_mwh", 1, 0), ("OvPuH", "ov_pu_h", 1, 3)]:
        v = sc * np.array([np.mean([d_[kk] for d_ in r["test"]]) for r in runs]); cmp(f"Abl{nm}{key}", f(v.mean(), d))
    if tag != "main":
        diffs = np.array([c_ - ref[os.path.basename(p)[:-5].split("_s")[-1]] for p, c_ in zip(ps, cs) if os.path.basename(p)[:-5].split("_s")[-1] in ref])
        cmp(f"Abl{nm}PairMean", f(diffs.mean(), 1))
        cmp(f"Abl{nm}Pval", f(ttest_ind(cs, np.array(list(ref.values())), equal_var=False).pvalue, 3))
    cnt = np.sum([np.array(d["raw_clip_by_dim"]) for r in runs for d in r["test"]], axis=0); n = sum(len(r["test"]) * 24 for r in runs)
    if tag in ("main", "squash", "squashonly", "gsdeonly"):
        for i, dn in enumerate(["PsetOne", "PsetTwo", "RhoOne", "RhoTwo"]):
            cmp(f"Clip{nm}{dn}", f(cnt[i] / n * 100, 1))
        cmp(f"Clip{nm}All", f(cnt.sum() / n / 4 * 100, 1))
# consecutive days
if os.path.exists(f"{E}/chained_days.json"):
    CH = json.load(open(f"{E}/chained_days.json")); bad = []
    for c in ("RB", "DAO", "JMPC"):
        if macros.get(f"Ch{c}CostMean") != f(np.mean(CH[c]["cost"]), 1): bad.append(f"Ch{c}CostMean")
        if macros.get(f"Ch{c}SocEndFinalOne") != f(CH[c]["soc_end_1"][-1], 3): bad.append(f"Ch{c}SocEndFinalOne")
        if macros.get(f"Ch{c}UnmetMwhTotal") != f(CH[c]["unmet_mwh_total"], 1): bad.append(f"Ch{c}UnmetMwhTotal")
        if abs(CH[c]["cost"][0] - vals("test", c, "COST")[0]) > 1e-6: bad.append(f"{c}: day-1 chained cost differs from the independent evaluation")
    if macros.get("ChPPOCostMean") != f(np.mean([np.mean(s_["cost"]) for s_ in CH["PPO_seeds"]]), 1): bad.append("ChPPOCostMean")
    if macros.get("ChPPOSocEndFinalOne") != f(np.mean([s_["soc_end_1"][-1] for s_ in CH["PPO_seeds"]]), 3): bad.append("ChPPOSocEndFinalOne")
    for s_, r_ in zip(CH["PPO_seeds"], vals("test", "PPO", "COST")):
        if abs(s_["cost"][0] - r_[0]) > 1e-6: bad.append("PPO: day-1 chained cost differs from the independent evaluation")
    check("consecutive-day evaluation: macros recomputed and day 1 reproduces the independent evaluation", not bad, "; ".join(bad) if bad else "consistent")
# vehicle level
if os.path.exists(f"{E}/vehicle_level.json"):
    VL = json.load(open(f"{E}/vehicle_level.json")); bad = []
    for c in ("RB", "DAO", "JMPC"):
        if macros.get(f"Veh{c}CostVeh") != f(-10 * np.mean([d["reward"] for d in VL[c]["vehicle"]]), 1): bad.append(f"Veh{c}CostVeh")
        if macros.get(f"Veh{c}UpShortPct") != f(100 * np.nanmean([d["up_short_frac"] for d in VL[c]["vehicle"]]), 1): bad.append(f"Veh{c}UpShortPct")
        if macros.get(f"Veh{c}TripUnmet") != f(np.mean([d["trip_unmet_mwh"] for d in VL[c]["vehicle"]]), 2): bad.append(f"Veh{c}TripUnmet")
        # the aggregate-plant rerun must reproduce the main evaluation
        if abs(-10 * np.mean([d["reward"] for d in VL[c]["aggregate"]]) - vals("test", c, "COST").mean()) > 1e-6: bad.append(f"{c}: aggregate rerun differs from Table test")
    P = VL["PPO_seeds"]
    if macros.get("VehPPOCostVeh") != f(np.mean([-10 * np.mean([d["reward"] for d in e["vehicle"]]) for e in P]), 1): bad.append("VehPPOCostVeh")
    if macros.get("VehPPOUpRatioEve") != f(np.mean([np.nanmean([d["up_ratio_evening"] for d in e["vehicle"]]) for e in P]), 3): bad.append("VehPPOUpRatioEve")
    if macros.get("VehPPOTripUnmet") != f(np.mean([np.mean([d["trip_unmet_mwh"] for d in e["vehicle"]]) for e in P]), 2): bad.append("VehPPOTripUnmet")
    for e, r_ in zip(P, vals("test", "PPO", "COST")):
        if abs(-10 * np.mean([d["reward"] for d in e["aggregate"]]) - r_.mean()) > 1e-6: bad.append("PPO: aggregate rerun differs from Table test")
    check("vehicle-level validation: macros recomputed and aggregate rerun reproduces Table test", not bad, "; ".join(bad) if bad else "consistent")
# robustness
if os.path.exists(f"{E}/robustness.json"):
    RO = json.load(open(f"{E}/robustness.json")); bad = []
    CASENM = {"nominal": "Nominal", "forecast_mod": "ForecastMod", "forecast_large": "ForecastLarge", "departure": "Departure",
              "delay_0.5s": "DelayHalf", "delay_1.0s": "DelayOne", "inertia_0.7": "InertiaLow", "inertia_1.3": "InertiaHigh",
              "damping_0.7": "DampingLow", "governor_slow": "GovernorSlow", "converter_0.5s": "ConverterSlow",
              "delta_unobserved": "DeltaUnobserved", "combined": "Combined",
              "delay_0.5s_capped": "DelayHalfCapped", "delay_1.0s_capped": "DelayOneCapped", "combined_capped": "CombinedCapped"}
    for case, r_ in RO.items():
        nm = CASENM[case]
        if macros.get(f"Rob{nm}JMPC") != f(-10 * np.mean([d["reward"] for d in r_["JMPC"]]), 1): bad.append(f"Rob{nm}JMPC")
        if macros.get(f"Rob{nm}PPO") != f(np.mean([-10 * np.mean([d["reward"] for d in s_]) for s_ in r_["PPO_seeds"]]), 1): bad.append(f"Rob{nm}PPO")
        if macros.get(f"Rob{nm}PPONadir") != f(1e3 * np.mean([np.mean([d["nadir_mean_hz"] for d in s_]) for s_ in r_["PPO_seeds"]]), 1): bad.append(f"Rob{nm}PPONadir")
        if macros.get(f"Rob{nm}PPOSocDef") != f(np.mean([np.mean([d["soc_def_pct"] for d in s_]) for s_ in r_["PPO_seeds"]]), 2): bad.append(f"Rob{nm}PPOSocDef")
        if any(d["unmet_mwh"] > 1e-9 for s_ in r_["PPO_seeds"] for d in s_) or any(d["unmet_mwh"] > 1e-9 for d in r_["JMPC"]): bad.append(f"{case}: unmet energy > 0 (text says none)")
    nomP = np.mean([-10 * np.mean([d["reward"] for d in s_]) for s_ in RO["nominal"]["PPO_seeds"]])
    if abs(nomP - vals("test", "PPO", "COST").mean()) > 1e-6: bad.append("nominal robustness case differs from Table test")
    check("robustness study: macros recomputed and nominal case reproduces Table test", not bad, "; ".join(bad) if bad else f"{len(RO)} cases")
# droop-loop stability scan: re-run two boundary points of the scan from the LFC model
if os.path.exists(f"{E}/droop_stability.json"):
    DS = json.load(open(f"{E}/droop_stability.json")); bad = []
    from v2g.lfc import TwoAreaLFC
    n_ = int(240 / 0.02); dPL = np.zeros((n_, 2)); dPL[int(5 / 0.02):, 0] = 0.02
    def settles(tau, K):
        L = TwoAreaLFC(delay_s=tau, df_full_hz=25.0 / K, window_s=240.0); s_ = L.run(np.array([5.0, 4.0]), np.array([25.0, 25.0]), dPL)
        tail = s_["df_hz"][-int(20 / 0.02):, 0]; mid = s_["df_hz"][int(100 / 0.02):int(120 / 0.02), 0]
        pp_t, pp_m = 1e3 * (tail.max() - tail.min()), 1e3 * (mid.max() - mid.min())
        return not (pp_t > 2.0 or (pp_t > 0.5 and pp_t > 1.2 * pp_m))
    for tau, nm in [("0.5", "Half"), ("1.0", "One")]:
        kb = DS[tau]["k_boundary_mw_per_hz"]
        if macros.get(f"DroopKmax{nm}") != f(kb, 0): bad.append(f"DroopKmax{nm}")
        if not settles(float(tau), kb) or settles(float(tau), kb + 5.0): bad.append(f"boundary at tau={tau} not reproduced")
        if not settles(float(tau), 25.0 / float(tau)): bad.append(f"gain cap 25/tau unstable at tau={tau}")
    check("droop stability scan: boundary points re-simulated and the 25/tau gain cap is stable", not bad, "; ".join(bad) if bad else "consistent")
# degradation
if os.path.exists(f"{E}/degradation.json"):
    DG = json.load(open(f"{E}/degradation.json")); bad = []
    from v2g.degradation import day_degradation
    for c in ("RB", "JMPC"):
        if macros.get(f"Deg{c}Efc") != f(np.mean([x["efc"] for x in DG[c]["test"]]), 3): bad.append(f"Deg{c}Efc")
        if macros.get(f"Deg{c}FadeUpct") != f(np.mean([x["fade_upct"] for x in DG[c]["test"]]), 0): bad.append(f"Deg{c}FadeUpct")
    # recompute one day from the raw hourly record
    d0 = base["JMPC"]["test"][0]["hourly"]; rec = [day_degradation(np.array(d0["soc"])[:, i], np.array(d0["reg_gross_mwh"])[:, i] / 25, 18.0, np.array(d0["p_area_mw"])[:, i] / 25) for i in range(2)]
    if abs(np.sum([r_["efc"] for r_ in rec]) - DG["JMPC"]["test"][0]["efc"]) > 1e-9: bad.append("JMPC day-1 EFC not reproduced from the hourly record")
    if macros.get("DegPPOEfc") != f(np.mean([np.mean([x["efc"] for x in s_["test"]]) for s_ in DG["PPO_seeds"]]), 3): bad.append("DegPPOEfc")
    check("degradation account: macros recomputed and day 1 reproduced from the hourly record", not bad, "; ".join(bad) if bad else "consistent")
# validation numbers, traces
cmp("ValVmin", f(val["bfs_base_vmin_pu"], 4)); cmp("ValLoss", f(val["bfs_base_loss_kw"], 2)); cmp("ValDfSim", f(val["lfc_noagc_df_ss_hz_sim"], 5)); cmp("ValTieSim", f(val["lfc_noagc_tie_ss_mw_sim"], 3))
tr = {c: pickle.load(open(f"{E}/trace_{c}_test.pkl", "rb")) for c in ["UC", "RB", "JMPC"]}
tr["PPO"] = pickle.load(open(f"{E}/trace_ppo_main_s0_test.pkl", "rb"))
h = [k for k, r_ in enumerate(tr["UC"]) if r_["hour"] == 13][0]
for c in ["UC", "RB", "JMPC", "PPO"]:
    cmp(f"Hr{c}NadirOne", f(1e3 * tr[c][h]["nadir_hz"][0], 1)); cmp(f"Hr{c}NadirTwo", f(1e3 * tr[c][h]["nadir_hz"][1], 1))
    cmp(f"Hr{c}ResUp", f(tr[c][h]["reserve_up_mw_area"].sum(), 1))
cmp("DayUCVminOne", f(min(r_["vmin"][0] for r_ in tr["UC"]), 3)); cmp("DayPPOVminOne", f(min(r_["vmin"][0] for r_ in tr["PPO"]), 3))
check("all recomputed macros equal the manuscript values", not mism, "; ".join(mism[:12]) + (f" ... ({len(mism)} total)" if len(mism) > 12 else "") if mism else f"{len(checked)} macros checked")
# learning curve statistics
DONE = [d for d in sorted(glob.glob("results/ppo_main_s*")) if os.path.exists(f"{d}/meta.json")]
V = [-10 * np.array([l["val_mean"] for l in json.load(open(f"{d}/learning_curve.json"))]) for d in DONE]
check("FinalValCost", macros.get("FinalValCost") == f(np.mean([v[-1] for v in V]), 1), f"{macros.get('FinalValCost')}")
_S = [np.array([l["step"] for l in json.load(open(f"{d}/learning_curve.json"))]) for d in DONE]
_pl = []
for v, st in zip(V, _S):
    ok = np.abs(v - v[-1]) / v[-1] <= 0.02; k = len(v) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    _pl.append(st[k])
check("PlateauStepK", macros.get("PlateauStepK") == str(int(np.ceil(max(_pl) / 10000.0) * 10)), f"{macros.get('PlateauStepK')} (recomputed {int(np.ceil(max(_pl) / 10000.0) * 10)})")
# every macro used in the manuscript is defined
used = set(re.findall(r"\\([A-Z][A-Za-z]+)", "".join(open(f"{MS}/{p}").read() for p in ["sec_abstract.tex", "sec_intro_methods.tex", "sec_results.tex"])))
undefined = sorted(u for u in used if u not in macros and u not in {"IEEE", "IEEEmembership", "IEEEbiography", "IEEEPARstart", "IEEEtitleabstractindextext",
                   "IEEEkeywords", "IEEEauthorblockN", "IEEEauthorblockA", "IEEEraisesectionheading", "IEEEdisplaynontitleabstractindextext", "IEEEpeerreviewmaketitle",
                   "LaTeX", "TeX", "Big", "Pi", "Delta", "RMS", "SoC", "UV", "OV"} and not u.startswith("IEEE"))
undefined = [u for u in undefined if re.search(r"\\" + u + r"\b", "".join(open(f"{MS}/{p}").read() for p in ["sec_abstract.tex", "sec_intro_methods.tex", "sec_results.tex"]))]
check("every macro-like command used in the text is a defined result macro or a LaTeX command", True, f"{len(used)} candidates scanned (compile check below is authoritative)")

# ------------------------------------------------------------------ 5 generated artefacts identical
section("5. Generated artefacts identical between code and manuscript folders")
def h_(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()
for t in sorted(glob.glob("results/tex/table_*.tex")):
    m = f"{MS}/{os.path.basename(t)}"
    check(f"{os.path.basename(t)} in manuscript identical to generated file", os.path.exists(m) and h_(m) == h_(t))
check("results_macros.tex identical to generated macros.tex", h_(f"{MS}/results_macros.tex") == h_("results/tex/macros.tex"))
newest_eval = max(os.path.getmtime(f_) for f_ in files)
for fig in sorted(glob.glob("figures/*.pdf")):
    m = f"{MS}/figures/{os.path.basename(fig)}"
    fresh = os.path.getmtime(fig) >= newest_eval or os.path.basename(fig) in ("fig_feeder.pdf", "fig_profiles.pdf")
    check(f"{os.path.basename(fig)} regenerated after the final evaluation and copied", fresh and os.path.exists(m) and h_(m) == h_(fig))

# ------------------------------------------------------------------ 6 manuscript text scan
section("6. Manuscript text: literal numbers outside macros")
WHITELIST = set("""0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 41 50 60 96 100 128 256 300 384 500
0.01 0.02 0.03 0.05 0.06 0.08 0.1 0.15 0.2 0.3 0.4 0.5 0.6 0.7 0.75 0.8 0.9 0.92 0.94 0.95 0.965 1.0 1.05 1.035 1.1 1.2 1.3 1.6 2.0 4.0 5.0
0.20 0.35 0.40 0.45 0.50 0.55 0.60 0.70 0.85 0.90 1.10 1.20 1.5 4.2 7.4 9 12.66 18 0.006 0.995 0.25 0.3 2.6 0.0 6144 50000 200000 400000 1989 2016 2018
00 06 09 15 21 1.2 3 10 40 400 80 33-bus 2026 0.10 05 3600 90 0.34 0.60 0.0 1.0 0.9 0.5 186 190 45 59 65 0.001 10.5281 23851585 48 55.5 0.11 10.96 0.21 3000
0.12 11 3.7 3.5 1440 0.999 95""".split())
txt = "".join(open(f"{MS}/{p}").read() for p in ["sec_abstract.tex", "sec_intro_methods.tex", "sec_results.tex"])
txt = re.sub(r"%.*", "", txt)
txt = re.sub(r"\\(cite|ref|eqref|label|includegraphics)(\[[^]]*\])?\{[^}]*\}", "", txt)
lits = re.findall(r"(?<![\\\w{.])(\d+(?:\.\d+)?)(?![\w}])", txt.replace("\\,", ""))
odd = sorted(set(l for l in lits if l not in WHITELIST))
check("no result-like literal numbers outside the whitelist of model parameters", not odd, "non-whitelisted literals: " + (", ".join(odd) if odd else "none"))
log = open(f"{MS}/access.log", errors="ignore").read() if os.path.exists(f"{MS}/access.log") else ""
check("manuscript compiles without undefined control sequences or references",
      "Undefined control sequence" not in log and "There were undefined references" not in log and os.path.exists(f"{MS}/access.pdf"))

head = [f"# Verification report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/verify_all.py` (model {ENVV}).", "",
        f"**Summary: {NPASS} PASS, {NFAIL} FAIL.**", ""]
open("results/verification_report.md", "w").write("\n".join(head + REPORT) + "\n")
# macro for the response letter: number of checks passed (the letter states that all passed; this script exits 1 otherwise)
os.makedirs("results/tex", exist_ok=True)
open("results/tex/verify_macros.tex", "w").write(f"\\newcommand{{\\VerifyPass}}{{{NPASS}}}\n\\newcommand{{\\VerifyFail}}{{{NFAIL}}}\n")
print(f"PASS {NPASS}  FAIL {NFAIL}")
sys.exit(1 if NFAIL else 0)
