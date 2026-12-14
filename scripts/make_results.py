"""Build LaTeX tables, number macros and result figures from results/eval/*.json (model v4).
Every number quoted in the manuscript is a macro written to results/tex/macros.tex; the
verification script recomputes the macros independently from the same raw files."""
import glob, json, os, pickle, sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, ttest_ind
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from figstyle import setup, save, SINGLE, DOUBLE, STYLE, panel, INK, INK2

setup()
E = "results/eval"
OUT = "results/tex"; os.makedirs(OUT, exist_ok=True); os.makedirs("figures", exist_ok=True)
BASES = ["UC", "RB", "DAO", "JDAO", "JMPC"]
CTRL = BASES + ["PPO"]
STYLE.setdefault("JDAO", dict(color="#8c6d31", ls="-.", marker="v", label="JDAO"))
STYLE.setdefault("JMPC", dict(color="#1b9e77", ls="-.", marker="D", label="JMPC"))
E_CAP, NF = 18.0, 25
rng = np.random.default_rng(0)


def load(name):
    return json.load(open(f"{E}/{name}.json"))


base = {c: load(c) for c in BASES if os.path.exists(f"{E}/{c}.json")}
ppo_runs = sorted(glob.glob(f"{E}/ppo_main_s*.json"))
ppo = [json.load(open(p)) for p in ppo_runs]
NSEED = len(ppo)
CTRL = [c for c in CTRL if c == "PPO" or c in base]


def arr(split, ctrl, key):
    """Per-day values. PPO: shape (seeds, days)."""
    if ctrl == "PPO":
        return np.array([[d[key] for d in r[split]] for r in ppo])
    return np.array([d[key] for d in base[ctrl][split]])


def cost(split, ctrl):
    return -10 * arr(split, ctrl, "reward")      # daily cost c = -r / 0.1


def get(split, ctrl, key):
    return cost(split, ctrl) if key == "COST" else arr(split, ctrl, key)


def fmt(x, d):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if abs(float(x)) < 0.5 * 10 ** (-d):
        x = 0.0   # no "-0.0"
    return f"{x:.{d}f}"


def pfmt(p):
    return (f"{p:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}") if p < 1e-3 else f"{p:.3f}"


def boot_ci(x, n=5000):
    """Bootstrap 95% CI of the mean of paired differences."""
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


mac = {}
def setm(name, val, d):
    mac[name] = fmt(val, d)


METRICS = [  # key, label, scale, decimals
    ("COST", "Daily performance cost $\\sum_t c_t$ (dimensionless)", 1, 1),
    ("viol_hours", "Voltage-band violations (area-hours)", 1, 1),
    ("uv_pu_h", "Undervoltage integral UV (p.u.$\\cdot$h)", 1, 2),
    ("ov_pu_h", "Overvoltage integral OV (p.u.$\\cdot$h)", 1, 3),
    ("vmin_day", "Minimum voltage (p.u.)", 1, 3),
    ("vmax_day", "Maximum voltage (p.u.)", 1, 3),
    ("iload_max", "Maximum branch loading (fraction of rating)", 1, 2),
    ("nadir_mean_hz", "Mean nadir (mHz)", 1e3, 1),
    ("nadir_max_hz", "Worst nadir (mHz)", 1e3, 1),
    ("f_rms_mhz", "RMS frequency deviation (mHz)", 1, 2),
    ("rocof_max", "Maximum RoCoF (Hz/s)", 1, 3),
    ("tie_rms_mw", "RMS tie-line deviation (MW)", 1, 2),
    ("reserve_up_mean_mw", "Committed upward reserve, both areas (MW)", 1, 1),
    ("reserve_dn_mean_mw", "Committed downward reserve, both areas (MW)", 1, 1),
    ("throughput_mwh", "Scheduled throughput, area level (MWh)", 1, 0),
    ("throughput_reg_mwh", "Regulation throughput, area level (MWh)", 1, 1),
    ("soc_def_pct", "Terminal energy deficit (SoC \\%-points)", 1, 2),
    ("unmet_mwh", "Unmet mobility energy (MWh)", 1, 2),
    ("proj_events", "Physical projections per day", 1, 1),
    ("proj_term_events", "Terminal projections per day", 1, 1),
    ("loss_mwh", "Energy loss, two feeders (MWh)", 1, 3),
]


def table(split, keys=None, label="", caption=""):
    rows = []
    for key, lab, sc, d in METRICS:
        if keys and key not in keys:
            continue
        cells = []
        for c in CTRL:
            v = get(split, c, key) * sc
            m = v.mean(); s = v.std(ddof=1) if v.ndim == 1 else v.reshape(-1).std(ddof=1)
            cell = f"{fmt(m, d)} $\\pm$ {fmt(s, d)}"
            if c == "PPO" and v.ndim == 2:
                cell += f" ({fmt(v.mean(axis=1).std(ddof=1), d)})"
            cells.append(cell)
        rows.append(lab + " & " + " & ".join(cells) + " \\\\")
    head = " & ".join(f"\\textbf{{{c}}}" for c in CTRL)
    return ("\\begin{table*}[!t]\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\centering\n\\scriptsize\n"
            "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{l" + "c" * len(CTRL) + "}\n\\toprule\n\\textbf{Metric} & " + head +
            "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


cap_t = (f"Results on the {len(base['UC']['test'])} held-out test days (mean $\\pm$ standard deviation across days). "
         f"PPO values are pooled over {NSEED} seeds; the value in parentheses is the standard deviation of the per-seed means. "
         "UC: uncontrolled; RB: rule-based; DAO: day-ahead optimization of set-points with a fixed reserve share; "
         "JDAO/JMPC: joint day-ahead optimization / joint MPC of set-points and reserve shares with the complete objective.")
cap_s = (f"Results on the {len(base['UC']['stress'])} out-of-distribution stress days (mean $\\pm$ standard deviation across days). "
         f"PPO values are pooled over {NSEED} seeds; the value in parentheses is the standard deviation of the per-seed means.")
open(f"{OUT}/table_test.tex", "w").write(table("test", label="tab:test", caption=cap_t))
open(f"{OUT}/table_stress.tex", "w").write(table("stress", keys=["COST", "viol_hours", "uv_pu_h", "ov_pu_h", "vmin_day",
     "vmax_day", "nadir_mean_hz", "nadir_max_hz", "rocof_max", "reserve_up_mean_mw", "reserve_dn_mean_mw", "soc_def_pct",
     "unmet_mwh", "proj_term_events"], label="tab:stress", caption=cap_s))

# ---- macros for every metric, relative changes, paired tests
for split, S in [("test", "T"), ("stress", "S")]:
    for c in CTRL:
        for key, lab, sc, d in METRICS:
            v = get(split, c, key) * sc
            nm = "".join(ch for ch in key.title() if ch.isalpha())
            setm(f"{S}{c}{nm}", v.mean(), d)
            setm(f"{S}{c}{nm}Sd", v.std(ddof=1) if v.ndim == 1 else v.reshape(-1).std(ddof=1), d)
            if c == "PPO":
                setm(f"{S}{c}{nm}SeedSd", v.mean(axis=1).std(ddof=1), d)
    pc = cost(split, "PPO").mean(axis=0)
    for c in BASES:
        bc = cost(split, c)
        setm(f"{S}RedCost{c}", 100 * (1 - pc.mean() / bc.mean()), 1)
        setm(f"{S}DiffCost{c}", pc.mean() - bc.mean(), 1)
        lo, hi = boot_ci(pc - bc); setm(f"{S}DiffCost{c}Lo", lo, 1); setm(f"{S}DiffCost{c}Hi", hi, 1)
        st = wilcoxon(pc, bc) if np.any(pc != bc) else None
        mac[f"{S}P{c}"] = pfmt(st.pvalue) if st else "1"
        mac[f"{S}Wins{c}"] = str(int(np.sum(pc < bc)))
    for key in ["uv_pu_h", "nadir_mean_hz", "throughput_mwh", "viol_hours", "nadir_max_hz", "rocof_max", "throughput_reg_mwh"]:
        nm = "".join(ch for ch in key.title() if ch.isalpha())
        p = get(split, "PPO", key).mean()
        for c in BASES:
            b = get(split, c, key).mean()
            setm(f"{S}Red{nm}{c}", 100 * (1 - p / b) if b != 0 else 0.0, 1)
    # metric-by-metric winner among the six controllers (lower is better except vmin)
    for key, lab, sc, d in METRICS:
        if key in ("vmin_day",):
            best = max(CTRL, key=lambda c: get(split, c, key).mean())
        else:
            best = min(CTRL, key=lambda c: get(split, c, key).mean())
        mac[f"{S}Best{''.join(ch for ch in key.title() if ch.isalpha())}"] = best
# benchmark ladder on the test days: joint decision, closed loop, learning
cT = {c: cost("test", c).mean() for c in CTRL}
setm("LadderJoint", cT["DAO"] - cT["JDAO"], 1); setm("LadderJointPct", 100 * (1 - cT["JDAO"] / cT["DAO"]), 1)
setm("LadderLoop", cT["JDAO"] - cT["JMPC"], 1); setm("LadderLoopPct", 100 * (1 - cT["JMPC"] / cT["JDAO"]), 1)
setm("LadderLearn", cT["PPO"] - cT["JMPC"], 1); setm("LadderLearnPct", 100 * (cT["PPO"] / cT["JMPC"] - 1), 1)   # positive: PPO above JMPC
setm("LadderTotal", cT["DAO"] - cT["PPO"], 1)
mac["NSeed"] = str(NSEED)
mac["NTest"] = str(len(base["UC"]["test"])); mac["NStress"] = str(len(base["UC"]["stress"]))
# metrics in which PPO is not the best controller (test days)
notbest = [lab.split(" (")[0] for key, lab, sc, d in METRICS if key not in ("proj_events", "proj_term_events", "loss_mwh")
           and mac[f"TBest{''.join(ch for ch in key.title() if ch.isalpha())}"] != "PPO"]
mac["TNotBestList"] = "; ".join(notbest) if notbest else "none"
mac["TNotBestN"] = str(len(notbest))

# ---- surrogate accuracy (JDAO open-loop plan: predicted vs realised cost)
if "JDAO" in base and base["JDAO"]["test"][0].get("plan_cost") is not None:
    rows = []
    for split, S in [("test", "T"), ("stress", "S")]:
        pred = np.array([d["plan_cost"] for d in base["JDAO"][split]]); real = cost(split, "JDAO")
        err = pred - real
        setm(f"Sur{S}Bias", err.mean(), 1); setm(f"Sur{S}Mae", np.abs(err).mean(), 1); setm(f"Sur{S}MaePct", 100 * np.abs(err).mean() / real.mean(), 1)
        setm(f"Sur{S}Corr", np.corrcoef(pred, real)[0, 1], 3); setm(f"Sur{S}Real", real.mean(), 1); setm(f"Sur{S}Pred", pred.mean(), 1)
        rows.append(f"{split} days ({len(real)}) & {fmt(pred.mean(), 1)} & {fmt(real.mean(), 1)} & {fmt(err.mean(), 1)} & {fmt(np.abs(err).mean(), 1)} & {fmt(100 * np.abs(err).mean() / real.mean(), 1)} & {fmt(np.corrcoef(pred, real)[0, 1], 3)} \\\\")
    txt = ("\\begin{table}[!t]\n\\caption{Accuracy of the JDAO/JMPC surrogates: cost of the day-ahead plan predicted by the "
           "surrogate model against the cost realized when the same plan is executed open loop on the plant (JDAO). "
           "The frequency part of the prediction is an expectation over the disturbance, the realized value uses the actual disturbances.}\n"
           "\\label{tab:surrogate}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lcccccc}\n\\toprule\n"
           "\\textbf{Set} & \\textbf{Predicted} & \\textbf{Realized} & \\textbf{Bias} & \\textbf{MAE} & \\textbf{MAE (\\%)} & \\textbf{Corr.}\\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{OUT}/table_surrogate.tex", "w").write(txt)

# ---- learning curves
DONE = [d for d in sorted(glob.glob("results/ppo_main_s*")) if os.path.exists(f"{d}/meta.json")]
curves = []
for d in DONE:
    L = json.load(open(f"{d}/learning_curve.json"))
    curves.append((np.array([l["step"] for l in L]), np.array([l["val_mean"] for l in L]),
                   np.array([l["train_mean"] if l["train_mean"] is not None else np.nan for l in L])))
n = min(len(c[0]) for c in curves)
steps = curves[0][0][:n]
V = np.stack([-10 * c[1][:n] for c in curves]); T = np.stack([-10 * c[2][:n] for c in curves])
last50 = steps >= steps[-1] - 50000
first = V[:, last50][:, 0]
mac["ConvChangePct"] = fmt(np.max(np.abs(V[:, -1] - first) / V[:, -1] * 100), 1)
mac["FinalValCost"] = fmt(V[:, -1].mean(), 1); mac["FinalValCostSd"] = fmt(V[:, -1].std(ddof=1), 1)
# plateau: first evaluation step after which the validation cost of every seed stays within 2% of its final value,
# rounded up to the next 10 000 steps and reported in thousands
_pl = []
for v in V:
    ok = np.abs(v - v[-1]) / v[-1] <= 0.02
    k = len(v) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    _pl.append(steps[k])
mac["PlateauStepK"] = str(int(np.ceil(max(_pl) / 10000.0) * 10))
best = np.array([v.min() for v in V]); mac["BestValCost"] = fmt(best.mean(), 1)
for c in BASES:
    setm(f"Val{c}", cost("val", c).mean(), 1)
mac["TrainSteps"] = f"{int(steps[-1]):,}".replace(",", "\\,")
walls = [json.load(open(f"{d}/meta.json"))["wall_s"] / 60 for d in DONE]
setm("TrainMin", np.mean(walls), 0)
cross = []
for c_ in curves:
    st = c_[0]; v = -10 * c_[1]
    below = np.where(v < cost("val", "JMPC").mean())[0]
    cross.append(st[below[0]] if len(below) else st[-1])
mac["CrossJMPCLo"] = f"{min(cross):,}".replace(",", "\\,"); mac["CrossJMPCHi"] = f"{max(cross):,}".replace(",", "\\,")
cross = []
for c_ in curves:
    st = c_[0]; v = -10 * c_[1]
    below = np.where(v < cost("val", "DAO").mean())[0]
    cross.append(st[below[0]] if len(below) else st[-1])
mac["CrossDAOLo"] = f"{min(cross):,}".replace(",", "\\,"); mac["CrossDAOHi"] = f"{max(cross):,}".replace(",", "\\,")

fig, ax = plt.subplots(figsize=(SINGLE, 2.4))
k = steps / 1e3
for X, lab, col, ls in [(T, "PPO, training episodes", "#6250d6", "--"), (V, "PPO, validation days", STYLE["PPO"]["color"], "-")]:
    m, s = np.nanmean(X, axis=0), np.nanstd(X, axis=0, ddof=1)
    ax.plot(k, m, color=col, ls=ls, lw=1.1, label=lab)
    ax.fill_between(k, m - s, m + s, color=col, alpha=0.18, lw=0)
for c in ["UC", "RB", "DAO", "JMPC"]:
    ax.axhline(cost("val", c).mean(), color=STYLE[c]["color"], ls=STYLE[c]["ls"], lw=1.0, label=f"{c}, validation days")
ax.set_xlabel("Environment steps ($\\times 10^3$)"); ax.set_ylabel("Daily performance cost")
ax.set_xlim(0, k[-1]); ax.set_ylim(100, 560)
ax.legend(fontsize=6, ncol=1, loc="center right", bbox_to_anchor=(1.0, 0.62))
save(fig, "fig_learning")

# ---- representative test day (day 0, PPO seed 0)
tr = {c: pickle.load(open(f"{E}/trace_{c}_test.pkl", "rb")) for c in BASES if os.path.exists(f"{E}/trace_{c}_test.pkl")}
tr["PPO"] = pickle.load(open(f"{E}/trace_ppo_main_s0_test.pkl", "rb"))
DAYC = [c for c in ["UC", "RB", "DAO", "JMPC", "PPO"] if c in tr]
hours = [r["hour"] for r in tr["UC"]]
xh = np.arange(24); xt = [f"{h:02d}" for h in hours]
fig, axs = plt.subplots(3, 2, figsize=(DOUBLE, 4.8), sharex=True)
def line(ax, c, y):
    st = STYLE[c]; ax.plot(xh, y, color=st["color"], ls=st["ls"], marker=st["marker"], label=st["label"], markersize=2.4, lw=0.9)
for c in DAYC:
    R = tr[c]
    line(axs[0, 0], c, [r["vmin"][0] for r in R]); line(axs[0, 1], c, [r["vmax"][1] for r in R])
    line(axs[1, 0], c, [r["p_set_mw"][0] * NF for r in R]); line(axs[1, 1], c, [r["p_set_mw"][1] * NF for r in R])
    line(axs[2, 0], c, [100 * r["soc"][0] for r in R]); line(axs[2, 1], c, [r["reserve_up_mw_area"].sum() for r in R])
# terminal requirement of area 1 (PPO day) and the downward reserve of PPO
axs[2, 0].plot(xh, [100 * r["e_req_end_mwh"][0] / E_CAP for r in tr["PPO"]], color=INK2, lw=0.7, ls=":", label="requirement $E^{\\mathrm{req}}_{1,t}$")
axs[2, 1].plot(xh, [r["reserve_dn_mw_area"].sum() for r in tr["PPO"]], color=STYLE["PPO"]["color"], lw=0.8, ls=":", label="PPO, downward")
axs[0, 0].axhline(0.95, color=INK2, lw=0.6); axs[0, 1].axhline(1.05, color=INK2, lw=0.6)
labs = ["Area 1 minimum voltage (p.u.)", "Area 2 maximum voltage (p.u.)", "Area 1 V2G set-point (MW)",
        "Area 2 V2G set-point (MW)", "Area 1 fleet SoC (%)", "Upward reserve, both areas (MW)"]
for a, l, ch in zip(axs.flat, labs, "abcdef"):
    a.set_ylabel(l); panel(a, ch)
for a in axs[2]:
    a.set_xticks(xh[::3]); a.set_xticklabels(xt[::3]); a.set_xlabel("Hour of day (h)"); a.set_xlim(-0.3, 23.3)
axs[0, 0].legend(ncol=3, fontsize=5.5, loc="lower right"); axs[2, 0].legend(fontsize=5.5, loc="upper right"); axs[2, 1].legend(fontsize=5.5, loc="upper right")
fig.tight_layout(h_pad=0.4, w_pad=1.0)
save(fig, "fig_day")

# ---- voltage heat maps, UC vs PPO
fig, axs = plt.subplots(2, 2, figsize=(DOUBLE, 3.6), sharex=True, sharey=True)
vmn, vmx = 0.88, 1.06
for j, c in enumerate(["UC", "PPO"]):
    for i in range(2):
        M = np.array([r[f"v{i+1}"] for r in tr[c]]).T   # bus x hour
        im = axs[i, j].imshow(M, aspect="auto", origin="lower", cmap="RdBu", vmin=vmn, vmax=vmx,
                              extent=[-0.5, 23.5, 0.5, 33.5], interpolation="nearest")
        axs[i, j].contour(np.arange(24), np.arange(1, 34), M, levels=[0.95, 1.05], colors=INK, linewidths=0.6)
        axs[i, j].set_title(f"Area {i+1}, {STYLE[c]['label']}", fontsize=8)
        axs[i, j].grid(False)
for a in axs[:, 0]: a.set_ylabel("Bus number")
for a in axs[1]:
    a.set_xticks(xh[::3]); a.set_xticklabels(xt[::3]); a.set_xlabel("Hour of day (h)")
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.015); cb.set_label("Voltage (p.u.)")
cb.ax.axhline(0.95, color=INK, lw=0.8); cb.ax.axhline(1.05, color=INK, lw=0.8)
save(fig, "fig_heatmap")

# ---- frequency transient at 13:00 (lowest inertia in Area 2)
hsel = [k_ for k_, r in enumerate(tr["UC"]) if r["hour"] == 13][0]
fig, axs = plt.subplots(2, 2, figsize=(DOUBLE, 3.4), sharex=True)
tt = np.arange(3000) * 0.02
for c in ["UC", "RB", "JMPC", "PPO"]:
    if c not in tr: continue
    s = tr[c][hsel]["trace"]; st = STYLE[c]
    kw = dict(color=st["color"], ls=st["ls"], label=st["label"], lw=1.0)
    axs[0, 0].plot(tt, s["df_hz"][:, 0] * 1e3, **kw); axs[0, 1].plot(tt, s["df_hz"][:, 1] * 1e3, **kw)
    axs[1, 0].plot(tt, s["ptie_mw"], **kw); axs[1, 1].plot(tt, s["pev_mw"].sum(axis=1), **kw)
for a, l, ch in zip(axs.flat, ["$\\Delta f_1$ (mHz)", "$\\Delta f_2$ (mHz)", "$\\Delta P_{\\mathrm{tie}}$ (MW)",
                               "V2G droop power (MW)"], "abcd"):
    a.set_ylabel(l); panel(a, ch); a.set_xlim(0, 60)
for a in axs[1]: a.set_xlabel("Time (s)")
axs[0, 1].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(h_pad=0.4, w_pad=1.0)
save(fig, "fig_freq")
from v2g.profiles import sample_scenario
_rt = np.random.default_rng(2026); sc0 = sample_scenario(_rt, "test")
h_ = tr["UC"][hsel]["hour"]
setm("HrHtwo", 4.0 * (1 - 0.35 * sc0["pv"][1, h_]), 2)
mac["FreqHour"] = f"{h_:02d}:00"
for c in ["UC", "RB", "JMPC", "PPO"]:
    if c in tr:
        setm(f"Hr{c}NadirTwo", 1e3 * tr[c][hsel]["nadir_hz"][1], 1); setm(f"Hr{c}NadirOne", 1e3 * tr[c][hsel]["nadir_hz"][0], 1)
        setm(f"Hr{c}Nadir", 1e3 * max(tr[c][hsel]["nadir_hz"]), 1)
        setm(f"Hr{c}ResUp", tr[c][hsel]["reserve_up_mw_area"].sum(), 1); setm(f"Hr{c}ResDn", tr[c][hsel]["reserve_dn_mw_area"].sum(), 1)
setm("DayUCVminOne", min(r["vmin"][0] for r in tr["UC"]), 3)
setm("DayPPOPeakOne", max(r["p_set_mw"][0] * NF for r in tr["PPO"]), 0)
setm("DayPPOVminOne", min(r["vmin"][0] for r in tr["PPO"]), 3)
setm("DayPPOSocEndOne", 100 * tr["PPO"][-1]["soc"][0], 1); setm("DayPPOSocTargetOne", 100 * sc0["soc0"][0], 1)
setm("DayPPOSocMinOne", 100 * min(r["soc"][0] for r in tr["PPO"]), 1)
hrs_d = np.array([r["hour"] for r in tr["PPO"]])
eve_h = np.isin(hrs_d, [18, 19, 20, 21])
setm("DayPPOResDnEve", np.mean([r["reserve_dn_mw_area"][0] for r, e_ in zip(tr["PPO"], eve_h) if e_]), 1)
setm("DayPPOResUpEve", np.mean([r["reserve_up_mw_area"][0] for r, e_ in zip(tr["PPO"], eve_h) if e_]), 1)

# ---- distributions across test days
fig, axs = plt.subplots(1, 4, figsize=(DOUBLE, 2.0))
for a, (key, lab, sc) in zip(axs, [("uv_pu_h", "Undervoltage (p.u.$\\cdot$h)", 1), ("nadir_mean_hz", "Mean nadir (mHz)", 1e3),
                                   ("throughput_mwh", "Scheduled throughput (MWh)", 1), ("reserve_up_mean_mw", "Upward reserve (MW)", 1)]):
    data = [get("test", c, key).reshape(-1) * sc for c in CTRL]
    bp = a.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                   flierprops=dict(markersize=2, markeredgewidth=0.4), medianprops=dict(color=INK, lw=0.9),
                   whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
    for p_, c in zip(bp["boxes"], CTRL):
        p_.set_facecolor(STYLE[c]["color"]); p_.set_alpha(0.75)
    a.set_xticks(range(1, len(CTRL) + 1)); a.set_xticklabels(CTRL, fontsize=6, rotation=45); a.set_ylabel(lab)
fig.tight_layout(w_pad=0.6)
save(fig, "fig_box")

# ---- learned policy: hourly reserve and set-point
rho = np.array([[d["hourly"]["rho"] for d in r["test"]] for r in ppo])      # seed, day, hour, area
pa = np.array([[d["hourly"]["p_area_mw"] for d in r["test"]] for r in ppo])
ru = np.array([[d["hourly"]["reserve_up_mw"] for d in r["test"]] for r in ppo]); rd = np.array([[d["hourly"]["reserve_dn_mw"] for d in r["test"]] for r in ppo])
hrs = ppo[0]["test"][0]["hourly"]["hour"]; order = np.argsort(hrs); hsort = np.sort(hrs)
fig, axs = plt.subplots(3, 1, figsize=(SINGLE, 4.4), sharex=True)
for i, (col, ls, mk) in enumerate([(STYLE["PPO"]["color"], "-", "o"), ("#eb6834", "--", "s")]):
    m = rho[..., i].reshape(-1, 24).mean(0)[order]; s = rho[..., i].reshape(-1, 24).std(0)[order]
    axs[0].plot(hsort, m, color=col, ls=ls, marker=mk, label=f"Area {i+1}", markersize=2.6, lw=0.9)
    axs[0].fill_between(hsort, np.clip(m - s, 0, 0.6), np.clip(m + s, 0, 0.6), color=col, alpha=0.15, lw=0)
    m = pa[..., i].reshape(-1, 24).mean(0)[order]; s = pa[..., i].reshape(-1, 24).std(0)[order]
    axs[1].plot(hsort, m, color=col, ls=ls, marker=mk, label=f"Area {i+1}", markersize=2.6, lw=0.9)
    axs[1].fill_between(hsort, m - s, m + s, color=col, alpha=0.15, lw=0)
    axs[2].plot(hsort, ru[..., i].reshape(-1, 24).mean(0)[order], color=col, ls="-", marker=mk, label=f"Area {i+1}, upward", markersize=2.6, lw=0.9)
    axs[2].plot(hsort, rd[..., i].reshape(-1, 24).mean(0)[order], color=col, ls=":", marker=mk, label=f"Area {i+1}, downward", markersize=2.6, lw=0.9, mfc="white")
axs[0].set_ylabel("Requested share $\\rho_{i,t}$"); axs[1].set_ylabel("V2G set-point (MW)"); axs[2].set_ylabel("Committed reserve (MW)")
axs[1].axhline(0, color=INK2, lw=0.6)
axs[2].set_xlabel("Hour of day (h)"); axs[2].set_xticks(range(0, 24, 3)); axs[2].set_xlim(-0.3, 23.3)
axs[0].legend(fontsize=6, loc="lower left"); axs[2].legend(fontsize=5.5, loc="upper left", ncol=2)
for a, ch in zip(axs, "abc"): panel(a, ch)
fig.tight_layout(h_pad=0.3)
save(fig, "fig_policy")
R = rho.reshape(-1, 24, 2); hh = np.array(hrs)
mid = (hh >= 10) & (hh <= 14); night = (hh <= 4); eve = (hh >= 18) & (hh <= 21)
setm("RhoMidTwo", R[:, mid, 1].mean(), 2); setm("RhoNightTwo", R[:, night, 1].mean(), 2)
setm("RhoMidOne", R[:, mid, 0].mean(), 2); setm("RhoNightOne", R[:, night, 0].mean(), 2); setm("RhoEveOne", R[:, eve, 0].mean(), 2)
RU = ru.reshape(-1, 24, 2); RD = rd.reshape(-1, 24, 2)
setm("ResUpEveOne", RU[:, eve, 0].mean(), 1); setm("ResDnEveOne", RD[:, eve, 0].mean(), 1)
setm("ResUpMidTwo", RU[:, mid, 1].mean(), 1); setm("ResDnMidTwo", RD[:, mid, 1].mean(), 1)
setm("ResUpNightOne", RU[:, night, 0].mean(), 1); setm("ResDnNightOne", RD[:, night, 0].mean(), 1)

# ---- network-aware reserve: how often and how much the feeder limits bind (test days)
for c in CTRL:
    runs = ppo if c == "PPO" else [base[c]]
    upE = np.array([d["reserve_up_energy_mean_mw"] for r in runs for d in r["test"]]); upN = np.array([d["reserve_up_mean_mw"] for r in runs for d in r["test"]])
    dnE = np.array([d["reserve_dn_energy_mean_mw"] for r in runs for d in r["test"]]); dnN = np.array([d["reserve_dn_mean_mw"] for r in runs for d in r["test"]])
    setm(f"Net{c}UpCutPct", 100 * (1 - upN.mean() / max(upE.mean(), 1e-9)), 1); setm(f"Net{c}DnCutPct", 100 * (1 - dnN.mean() / max(dnE.mean(), 1e-9)), 1)
    setm(f"Net{c}Asym", upN.mean() / max(dnN.mean(), 1e-9), 2)
    # hourly: fraction of area-hours in which the downward reserve is zero although energy headroom exists
    hu = np.array([d["hourly"]["reserve_up_mw"] for r in runs for d in r["test"]]); hd = np.array([d["hourly"]["reserve_dn_mw"] for r in runs for d in r["test"]])
    hr_ = np.array(hrs)
    ev_ = np.isin(hr_, [17, 18, 19, 20, 21, 22])
    setm(f"Net{c}DnZeroEvePct", 100 * np.mean(hd[:, ev_, 0] < 1e-6), 0)     # area 1 evening
    setm(f"Net{c}DnZeroAllPct", 100 * np.mean(hd < 1e-6), 0); setm(f"Net{c}UpZeroAllPct", 100 * np.mean(hu < 1e-6), 0)

# ---- ablation, weight sensitivity and bounded-action variants (full budget)
TAGNAME = {"main": "Main", "noOV": "NoOV", "noF": "NoF", "noDeg": "NoDeg", "wV25": "WvLow", "wV100": "WvHigh", "wF2": "WfLow",
           "wF8": "WfHigh", "squash": "Squash", "squashonly": "SquashOnly", "gsdeonly": "GsdeOnly", "nodelta": "NoDelta"}
LABEL = {"main": "Full reward, clipped Gaussian (reference)", "noOV": "$w_{\\mathrm{ov}}=0$ (no overvoltage term)",
         "noF": "$w_f=w_{\\mathrm{tie}}=0$ (no frequency terms)", "noDeg": "$w_{\\mathrm{deg}}=0$ (no throughput term)",
         "wV25": "$w_V=25$ (half)", "wV100": "$w_V=100$ (double)", "wF2": "$w_f=2$ (half)", "wF8": "$w_f=8$ (double)",
         "squash": "Squashed output + gSDE", "squashonly": "Squashed output, Gaussian exploration", "gsdeonly": "Clipped output + gSDE",
         "nodelta": "$\\delta$ not observed"}
AKEYS = [("COST", 1, 1), ("uv_pu_h", 1, 2), ("ov_pu_h", 1, 3), ("nadir_mean_hz", 1e3, 1),
         ("reserve_up_mean_mw", 1, 1), ("throughput_mwh", 1, 0), ("soc_def_pct", 1, 2)]
def runs_of(tag):
    return [json.load(open(p)) for p in sorted(glob.glob(f"{E}/ppo_{tag}_s*.json"))]
def seedvals(runs, key, sc, split="test"):
    if key == "COST":
        return np.array([-10 * np.mean([d["reward"] for d in r[split]]) for r in runs])
    return sc * np.array([np.mean([d[key] for d in r[split]]) for r in runs])
def conv_change(tag):
    out = []
    for d in sorted(glob.glob(f"results/ppo_{tag}_s*")):
        L = json.load(open(f"{d}/learning_curve.json"))
        st = np.array([l["step"] for l in L]); v = np.array([l["val_mean"] for l in L])
        first = v[st >= st[-1] - 50000][0]
        out.append(abs(v[-1] - first) / abs(v[-1]) * 100)
    return out
REF = runs_of("main")
def abl_table(tags, label, caption, with_tests=True):
    rows = []
    for tag in tags:
        runs = runs_of(tag)
        if not runs:
            continue
        cells = []
        for key, sc, d in AKEYS:
            v = seedvals(runs, key, sc)
            cells.append(f"{fmt(v.mean(), d)} $\\pm$ {fmt(v.std(ddof=1), d)}" if len(v) > 1 else fmt(v.mean(), d))
            nm = "".join(ch for ch in key.title() if ch.isalpha())
            setm(f"Abl{TAGNAME[tag]}{nm}", v.mean(), d); setm(f"Abl{TAGNAME[tag]}{nm}Sd", v.std(ddof=1) if len(v) > 1 else 0, d)
        cs = seedvals(runs, "COST", 1)
        mac[f"Abl{TAGNAME[tag]}SeedCosts"] = ", ".join(fmt(c_, 1) for c_ in cs)
        mac[f"Abl{TAGNAME[tag]}N"] = str(len(runs))
        cc = conv_change(tag); setm(f"Abl{TAGNAME[tag]}ConvMax", max(cc), 1)
        # paired by seed against the reference (same seed = same initial weights and scenario stream)
        if tag != "main" and with_tests:
            ref_by = {os.path.basename(p).split("_s")[-1][:-5]: r for p, r in zip(sorted(glob.glob(f"{E}/ppo_main_s*.json")), REF)}
            diffs = []
            for p, r in zip(sorted(glob.glob(f"{E}/ppo_{tag}_s*.json")), runs):
                sd_ = os.path.basename(p).split("_s")[-1][:-5]
                if sd_ in ref_by:
                    diffs.append(-10 * np.mean([d["reward"] for d in r["test"]]) + 10 * np.mean([d["reward"] for d in ref_by[sd_]["test"]]))
            diffs = np.array(diffs)
            mac[f"Abl{TAGNAME[tag]}PairDiffs"] = ", ".join(("+" if x_ >= 0 else "$-$") + fmt(abs(x_), 1) for x_ in diffs)
            setm(f"Abl{TAGNAME[tag]}PairMean", diffs.mean(), 1)
            lo, hi = boot_ci(diffs); setm(f"Abl{TAGNAME[tag]}PairLo", lo, 1); setm(f"Abl{TAGNAME[tag]}PairHi", hi, 1)
            p = ttest_ind(cs, seedvals(REF, "COST", 1), equal_var=False).pvalue if len(cs) > 1 else np.nan
            setm(f"Abl{TAGNAME[tag]}Pval", p, 3)
            # effect size: Hedges g against the reference seeds
            a_, b_ = cs, seedvals(REF, "COST", 1)
            sp = np.sqrt(((len(a_) - 1) * a_.var(ddof=1) + (len(b_) - 1) * b_.var(ddof=1)) / (len(a_) + len(b_) - 2))
            setm(f"Abl{TAGNAME[tag]}Hedges", (a_.mean() - b_.mean()) / sp * (1 - 3 / (4 * (len(a_) + len(b_)) - 9)), 2)
            test_cell = f" & {fmt(diffs.mean(), 1)} [{fmt(lo, 1)}, {fmt(hi, 1)}]"
        else:
            test_cell = " & --"
        rows.append(LABEL[tag] + f" ({len(runs)})" + " & " + " & ".join(cells) + test_cell + " \\\\")
    txt = ("\\begin{table*}[!t]\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\centering\n\\scriptsize\n"
           "\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{p{4.6cm}cccccccc}\n\\toprule\n"
           "\\textbf{Variant (seeds)} & \\textbf{Cost} & \\textbf{UV} & \\textbf{OV} & "
           "\\textbf{Nadir} & \\textbf{Up. res.} & \\textbf{Thr.} & \\textbf{Term.} & "
           "\\textbf{Cost change}\\\\\n"
           " & & \\textbf{(p.u.$\\cdot$h)} & \\textbf{(p.u.$\\cdot$h)} & \\textbf{(mHz)} & \\textbf{(MW)} & \\textbf{(MWh)} & \\textbf{def. (\\%)} & "
           "\\textbf{vs. ref. [95\\% CI]}\\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return txt
cap_a = ("Reward ablation on the test days (mean $\\pm$ standard deviation across seeds). Every policy is trained for "
         "400\\,000 steps with the modified reward and evaluated with the full cost \\eqref{eq:cost}. The last column is the "
         "seed-paired difference of the daily cost to the reference with its bootstrap 95\\% confidence interval.")
cap_w = ("Reward-weight sensitivity on the test days (mean $\\pm$ standard deviation across seeds; 400\\,000 steps; "
         "evaluation with the nominal weights of Table~\\ref{tab:params}).")
cap_c = ("Bounded-action and exploration variants on the test days (400\\,000 steps, three seeds each; evaluation with the "
         "nominal cost).")
if REF:
    setm("AblConvMaxAll", max(max(conv_change(t)) for t in TAGNAME if runs_of(t)), 1)
    open(f"{OUT}/table_ablation.tex", "w").write(abl_table(["main", "noOV", "noF", "noDeg"], "tab:ablation", cap_a))
    open(f"{OUT}/table_sensitivity.tex", "w").write(abl_table(["main", "wV25", "wV100", "wF2", "wF8"], "tab:sensitivity", cap_w))
    open(f"{OUT}/table_variants.tex", "w").write(abl_table(["main", "squash", "squashonly", "gsdeonly", "nodelta"], "tab:variants", cap_c))
    def decomp(runs):
        tot = seedvals(runs, "COST", 1)
        v = np.array([np.mean([d["cost_v"] for d in r["test"]]) for r in runs])
        f_ = np.array([np.mean([d["cost_f"] for d in r["test"]]) for r in runs])
        dg = np.array([np.mean([d["cost_d"] for d in r["test"]]) for r in runs])
        tm = np.array([np.mean([d["cost_t"] for d in r["test"]]) for r in runs])
        return dict(Tot=tot.mean(), V=v.mean(), F=f_.mean(), Deg=dg.mean(), Term=tm.mean(), Rest=(tot - v - f_ - dg - tm).mean())
    for tag in TAGNAME:
        r_ = runs_of(tag)
        if r_:
            for k_, v_ in decomp(r_).items():
                setm(f"Abl{TAGNAME[tag]}Cost{k_}", v_, 1)
            setm(f"Abl{TAGNAME[tag]}ReserveRedPct", 100 * (1 - seedvals(r_, "reserve_up_mean_mw", 1).mean() / seedvals(REF, "reserve_up_mean_mw", 1).mean()), 0)
    for c in BASES:
        for k_, v_ in decomp([base[c]]).items():
            setm(f"Decomp{c}Cost{k_}", v_, 1)

# ---- raw-action clipping per dimension
def clip_by_dim(tag):
    runs = runs_of(tag)
    if not runs:
        return None
    cnt = np.sum([np.array(d["raw_clip_by_dim"]) for r in runs for d in r["test"]], axis=0)
    n = sum(len(r["test"]) * 24 for r in runs)
    return cnt / n * 100, n, len(runs)
crow = []
for tag in ["main", "squash", "squashonly", "gsdeonly"]:
    cd = clip_by_dim(tag)
    if cd is None:
        continue
    pct, n, k = cd
    for i, nm in enumerate(["PsetOne", "PsetTwo", "RhoOne", "RhoTwo"]):
        setm(f"Clip{TAGNAME[tag]}{nm}", pct[i], 1)
    setm(f"Clip{TAGNAME[tag]}All", pct.mean(), 1)
    crow.append(f"{LABEL[tag]} ({k}) & " + " & ".join(fmt(x, 1) for x in pct) + f" & {fmt(pct.mean(), 1)} \\\\")
mac["ClipDimAll"] = mac.get("ClipMainAll", "0")
txt = ("\\begin{table}[!t]\n\\caption{Share of hourly decisions on the test days in which the raw policy output of each action "
       "component lies outside $[-1,1]$ (deterministic policy mean; squashed outputs are inside the box by construction).}\n"
       "\\label{tab:clip}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lccccc}\n\\toprule\n"
       "\\textbf{Policy (seeds)} & $p_1$ & $p_2$ & $\\rho_1$ & $\\rho_2$ & \\textbf{All}\\\\\n\\midrule\n" + "\n".join(crow) +
       "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
open(f"{OUT}/table_clip.tex", "w").write(txt)
# median excess of the raw mean beyond the box (from the clip breakdown file if present)
if os.path.exists("results/raw_clip_breakdown.json"):
    rb_ = json.load(open("results/raw_clip_breakdown.json"))
    setm("ClipMedianExcess", rb_.get("median_excess", 0.0), 2); setm("ClipMaxExcess", rb_.get("max_excess", 0.0), 2)

# ---- regulation energy and feasibility audit
def regv(split, c, key):
    return get(split, c, key).reshape(-1)
rrows = []
for c in CTRL:
    cum = regv("test", c, "reg_batt_mwh"); win = regv("test", c, "reg_batt_mwh_w"); sch = regv("test", c, "sched_batt_abs_mwh")
    runs_c = ppo if c == "PPO" else [base[c]]
    hourly_both = np.array([np.array(d["hourly"]["reg_batt_mwh"]).sum(axis=1) for r in runs_c for d in r["test"]])
    gross = np.array([d["reg_gross_dec_mwh"] for r in runs_c for d in r["test"]])
    share_gross = 100 * gross.sum() / max(sch.sum(), 1e-9)
    setm(f"Reg{c}CumMean", cum.mean(), 2); setm(f"Reg{c}HrMax", np.abs(hourly_both).max(), 3); setm(f"Reg{c}HrMean", np.abs(hourly_both).mean(), 3)
    setm(f"Reg{c}ShareGross", share_gross, 2); setm(f"Reg{c}GrossDay", gross.mean(), 2)
    full = np.array([d["reg_gross_full_mwh"] for r in runs_c for d in r["test"]])
    setm(f"Trk{c}GrossFull", full.mean(), 2); setm(f"Trk{c}GrossDec", gross.mean(), 2)
    setm(f"Trk{c}GrossDecRatio", gross.mean() / max(full.mean(), 1e-9), 2)
    setm(f"Trk{c}SatFrac", 100 * np.mean([d["sat_frac_full"] for r in runs_c for d in r["test"]]), 2)
    for split, S in [("test", "T"), ("stress", "S")]:
        mac[f"{S}{c}RawClip"] = str(int(regv(split, c, "raw_clip_events").sum())); mac[f"{S}{c}Proj"] = str(int(regv(split, c, "proj_events").sum()))
        mac[f"{S}{c}ProjTerm"] = str(int(regv(split, c, "proj_term_events").sum()))
        setm(f"{S}{c}PwExcess", regv(split, c, "pw_excess_max_mw").max(), 3); setm(f"{S}{c}EViol", regv(split, c, "e_viol_mwh").max(), 3)
        setm(f"{S}{c}ReqShortMax", regv(split, c, "req_short_max_mwh").max(), 3)
        setm(f"{S}{c}UnmetMax", regv(split, c, "unmet_mwh").max(), 2)
    rrows.append(f"{STYLE[c]['label']} & {fmt(np.abs(hourly_both).mean(), 3)} & {fmt(np.abs(hourly_both).max(), 3)} & {fmt(cum.mean(), 2)} $\\pm$ {fmt(cum.std(ddof=1), 2)} & "
                 f"{fmt(gross.mean(), 2)} & {fmt(full.mean(), 2)} & {fmt(share_gross, 2)} & {int(regv('test', c, 'proj_events').sum())} & "
                 f"{int(regv('test', c, 'proj_term_events').sum())} & {fmt(regv('test', c, 'pw_excess_max_mw').max(), 3)} & "
                 f"{fmt(regv('test', c, 'e_viol_mwh').max(), 3)} & {fmt(regv('test', c, 'req_short_max_mwh').max(), 3)} \\\\")
mac["RegClosureMax"] = f"{max(regv(s_, c, 'energy_closure_err_mwh').max() for s_ in ['test', 'stress'] for c in CTRL):.1e}".replace("e-", "\\times10^{-") + "}"
setm("ReqShortMaxAll", max(regv(s_, c, "req_short_max_mwh").max() for s_ in ["test", "stress"] for c in CTRL), 3)
setm("PwExcessMaxAll", max(regv(s_, c, "pw_excess_max_mw").max() for s_ in ["test", "stress"] for c in CTRL), 3)
setm("EViolMaxAll", max(regv(s_, c, "e_viol_mwh").max() for s_ in ["test", "stress"] for c in CTRL), 3)
setm("IloadMaxAll", max(regv(s_, c, "iload_max").max() for s_ in ["test", "stress"] for c in CTRL), 2)
txt = ("\\begin{table*}[!t]\n\\caption{Energy exchanged by the V2G droop loop and feasibility audit on the test days "
       "(area level, both areas). Regulation energy is the battery-side energy including the efficiencies; negative values reduce "
       "stored energy. Gross energy is reported for the decomposed treatment used in the energy balance and for the exact 3600-s "
       "simulation of every hour. The share is the gross regulation energy relative to the battery energy of the scheduled set-points. "
       "Counts are summed over all test days (and seeds for PPO). The last three columns are the largest excess of scheduled plus droop "
       "power over the charger and energy limits, the largest SoC-limit violation, and the largest shortfall against the terminal "
       "requirement; all are zero to numerical precision.}\n\\label{tab:regenergy}\n"
       "\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lccccccccccc}\n\\toprule\n"
       "& \\multicolumn{6}{c}{\\textbf{Regulation energy}} & \\multicolumn{5}{c}{\\textbf{Feasibility audit}}\\\\\n"
       "\\cmidrule(lr){2-7}\\cmidrule(lr){8-12}\n"
       "\\textbf{Controller} & \\textbf{Mean $|\\cdot|$/h} & \\textbf{Max $|\\cdot|$/h} & \\textbf{Net daily} & "
       "\\textbf{Gross, dec.} & \\textbf{Gross, exact} & \\textbf{Share of} & \\textbf{Phys.} & \\textbf{Term.} & \\textbf{Power} & "
       "\\textbf{SoC-limit} & \\textbf{Req.}\\\\\n"
       " & \\textbf{(MWh)} & \\textbf{(MWh)} & \\textbf{(MWh)} & \\textbf{(MWh)} & \\textbf{(MWh)} & \\textbf{sched. (\\%)} & "
       "\\textbf{proj.} & \\textbf{proj.} & \\textbf{excess (MW)} & \\textbf{viol. (MWh)} & \\textbf{short. (MWh)}\\\\\n\\midrule\n"
       + "\n".join(rrows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
open(f"{OUT}/table_regenergy.tex", "w").write(txt)

# ---- consecutive days
if os.path.exists("results_v3_archive/eval/chained_days.json"):      # first-revision values quoted for comparison
    CH3 = json.load(open("results_v3_archive/eval/chained_days.json"))
    setm("ChLegacyUnmet", CH3["PPO"]["unmet_mwh_total"], 1); setm("ChLegacySocEndOne", CH3["PPO"]["soc_end_final_1"], 3)
    setm("ChLegacySocFirstOne", CH3["PPO"]["soc_end_first_1"], 3)
if os.path.exists(f"{E}/chained_days.json"):
    CH = json.load(open(f"{E}/chained_days.json"))
    CCH = [c for c in ["RB", "DAO", "JMPC"] if c in CH]
    ROWS = [("Daily performance cost, 30 consecutive days", "cost_mean", 1, 1),
            ("Residual terminal deficit, mean per day (SoC \\%-points)", "soc_def_pct_mean", 1, 2),
            ("Area-1 SoC after day 1 / after day 30", ("soc_end_first_1", "soc_end_final_1"), 1, 3),
            ("Area-2 SoC after day 1 / after day 30", ("soc_end_first_2", "soc_end_final_2"), 1, 3),
            ("Lowest end-of-day SoC of any area and day", "soc_end_min", 1, 3),
            ("Days with unmet mobility energy (of 30)", "unmet_days", 1, 1),
            ("Unmet mobility energy over 30 days (MWh, area level)", "unmet_mwh_total", 1, 1),
            ("Largest shortfall against the requirement (MWh)", "req_short_max_mwh", 1, 3),
            ("Undervoltage, mean per day (p.u.$\\cdot$h)", "uv_pu_h_mean", 1, 2)]
    rows = []
    for lab, k, sc, d in ROWS:
        cells = []
        for c in CCH + ["PPO"]:
            src = CH[c] if c != "PPO" else CH["PPO"]
            if isinstance(k, tuple):
                cells.append(" / ".join(fmt(src[kk] * sc, d) for kk in k))
            else:
                cells.append(f"{fmt(src[k] * sc, d)}" + (f" $\\pm$ {fmt(CH['PPO_sd'][k] * sc, d)}" if c == "PPO" else ""))
        rows.append(lab + " & " + " & ".join(cells) + " \\\\")
        for kk in (k if isinstance(k, tuple) else (k,)):
            nm = "".join(w.title() for w in kk.split("_")).replace("1", "One").replace("2", "Two")
            for c in CCH + ["PPO"]:
                setm(f"Ch{c}{nm}", CH[c][kk] * sc, d)
    setm("ChTargetOne", CH["RB"]["soc_target_1"], 3); setm("ChTargetTwo", CH["RB"]["soc_target_2"], 3)
    setm("ChPPOCostRise", (CH["PPO"]["cost_mean"] / cost("test", "PPO").mean() - 1) * 100, 1)
    setm("ChJMPCCostRise", (CH["JMPC"]["cost_mean"] / cost("test", "JMPC").mean() - 1) * 100, 1)
    setm("ChRedCostJMPC", (1 - CH["PPO"]["cost_mean"] / CH["JMPC"]["cost_mean"]) * 100, 1)
    setm("ChRedCostDAO", (1 - CH["PPO"]["cost_mean"] / CH["DAO"]["cost_mean"]) * 100, 1)
    head = " & ".join(f"\\textbf{{{c}}}" for c in CCH + ["PPO"])
    txt = ("\\begin{table}[!t]\n\\caption{The 30 test days run consecutively with the terminal fleet energy of each day carried into "
           "the next and a fixed terminal target equal to the start-of-day energy of day 1 (Area 1: " + mac["ChTargetOne"] + ", Area 2: " + mac["ChTargetTwo"] +
           "). Load, PV, availability and disturbances are identical to Table~\\ref{tab:test}. PPO values are the mean $\\pm$ standard deviation over the five seeds.}\n"
           "\\label{tab:chained}\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{p{2.6cm}" + "c" * (len(CCH) + 1) + "}\n\\toprule\n\\textbf{Quantity} & " + head +
           "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{OUT}/table_chained.tex", "w").write(txt)

# ---- vehicle-level validation
if os.path.exists(f"{E}/vehicle_level.json"):
    VL = json.load(open(f"{E}/vehicle_level.json"))
    def vmean(entry, key, which="vehicle"):
        return float(np.nanmean([d[key] for d in entry[which]]))
    def vcost(entry, which):
        return -10 * float(np.mean([d["reward"] for d in entry[which]]))
    ROWS = [("Cost, aggregate plant", lambda e: vcost(e, "aggregate"), 1), ("Cost, vehicle-level plant", lambda e: vcost(e, "vehicle"), 1),
            ("UV, aggregate / vehicle-level (p.u.$\\cdot$h)", lambda e: (vmean(e, "uv_pu_h", "aggregate"), vmean(e, "uv_pu_h")), 2),
            ("Mean nadir, aggregate / vehicle-level (mHz)", lambda e: (1e3 * vmean(e, "nadir_mean_hz", "aggregate"), 1e3 * vmean(e, "nadir_mean_hz")), 1),
            ("Committed upward reserve (MW)", lambda e: vmean(e, "up_committed_mean_mw"), 1),
            ("Deliverable upward reserve (MW)", lambda e: vmean(e, "up_delivered_mean_mw"), 1),
            ("Area-hours with upward shortfall (\\%)", lambda e: 100 * vmean(e, "up_short_frac"), 1),
            ("Deliverable/committed upward ratio, all hours", lambda e: vmean(e, "up_ratio_mean"), 3),
            ("Deliverable/committed upward ratio, 17--22 h", lambda e: vmean(e, "up_ratio_evening"), 3),
            ("Deliverable/committed upward ratio, lowest-SoC quartile", lambda e: vmean(e, "up_ratio_lowsoc"), 3),
            ("Area-hours with downward shortfall (\\%)", lambda e: 100 * vmean(e, "dn_short_frac"), 1),
            ("Set-point shortfall (MWh/day, area level)", lambda e: vmean(e, "setpoint_short_mwh"), 2),
            ("Set-point shortfall (\\% of scheduled energy)", lambda e: 100 * vmean(e, "setpoint_short_frac"), 1),
            ("Vehicle-level unmet trip energy (MWh/day, area level)", lambda e: vmean(e, "trip_unmet_mwh"), 2),
            ("Fleet SoC standard deviation, mean over hours", lambda e: vmean(e, "soc_sd_mean"), 3),
            ("\\emph{Naive allocation:} cost", lambda e: vcost(e, "naive"), 1),
            ("\\emph{Naive allocation:} area-hours with upward shortfall (\\%)", lambda e: 100 * vmean(e, "up_short_frac", "naive"), 1),
            ("\\emph{Naive allocation:} deliverable/committed upward ratio, 17--22 h", lambda e: vmean(e, "up_ratio_evening", "naive"), 3),
            ("\\emph{Naive allocation:} unmet trip energy (MWh/day, area level)", lambda e: vmean(e, "trip_unmet_mwh", "naive"), 2)]
    VC = [c for c in ["UC", "RB", "DAO", "JMPC"] if c in VL]
    rows = []
    for lab, f, d in ROWS:
        cells = []
        for c in VC + ["PPO"]:
            if c == "PPO":
                vals = [f(e) for e in VL["PPO_seeds"]]
                if isinstance(vals[0], tuple):
                    cells.append(" / ".join(fmt(np.mean([v[j] for v in vals]), d) for j in range(2)))
                else:
                    cells.append(f"{fmt(np.mean(vals), d)} $\\pm$ {fmt(np.std(vals, ddof=1), d)}")
            elif c == "UC" and ("Set-point" in lab or "reserve" in lab.lower() or "shortfall" in lab):
                cells.append("--")   # UC dispatches no set-point and commits no reserve
            else:
                v = f(VL[c]); cells.append(" / ".join(fmt(x, d) for x in v) if isinstance(v, tuple) else fmt(v, d))
        rows.append(lab + " & " + " & ".join(cells) + " \\\\")
    # macros
    for c in VC:
        setm(f"VehNaive{c}TripUnmet", vmean(VL[c], "trip_unmet_mwh", "naive"), 2); setm(f"VehNaive{c}UpShortPct", 100 * vmean(VL[c], "up_short_frac", "naive"), 1)
        setm(f"VehNaive{c}Cost", vcost(VL[c], "naive"), 1); setm(f"VehNaive{c}TripUnmetPct", 100 * vmean(VL[c], "trip_unmet_mwh", "naive") / (2 * 2.7 * NF), 1)
        setm(f"Veh{c}TripUnmetPct", 100 * vmean(VL[c], "trip_unmet_mwh") / (2 * 2.7 * NF), 1)
        setm(f"Veh{c}CostAgg", vcost(VL[c], "aggregate"), 1); setm(f"Veh{c}CostVeh", vcost(VL[c], "vehicle"), 1)
        setm(f"Veh{c}UpShortPct", 100 * vmean(VL[c], "up_short_frac"), 1); setm(f"Veh{c}UpRatio", vmean(VL[c], "up_ratio_mean"), 3)
        setm(f"Veh{c}UpRatioEve", vmean(VL[c], "up_ratio_evening"), 3); setm(f"Veh{c}UpRatioLow", vmean(VL[c], "up_ratio_lowsoc"), 3)
        setm(f"Veh{c}TripUnmet", vmean(VL[c], "trip_unmet_mwh"), 2); setm(f"Veh{c}SetShort", vmean(VL[c], "setpoint_short_mwh"), 2)
        setm(f"Veh{c}SetShortPct", 100 * vmean(VL[c], "setpoint_short_frac"), 1)
    P = VL["PPO_seeds"]
    setm("VehPPOCostAgg", np.mean([vcost(e, "aggregate") for e in P]), 1); setm("VehPPOCostVeh", np.mean([vcost(e, "vehicle") for e in P]), 1)
    setm("VehPPOCostVehSd", np.std([vcost(e, "vehicle") for e in P], ddof=1), 1)
    setm("VehPPOCostRisePct", 100 * (np.mean([vcost(e, "vehicle") for e in P]) / np.mean([vcost(e, "aggregate") for e in P]) - 1), 1)
    setm("VehJMPCCostRisePct", 100 * (vcost(VL["JMPC"], "vehicle") / vcost(VL["JMPC"], "aggregate") - 1), 1)
    for key, nm, sc, d in [("up_short_frac", "UpShortPct", 100, 1), ("up_ratio_mean", "UpRatio", 1, 3), ("up_ratio_evening", "UpRatioEve", 1, 3),
                           ("up_ratio_lowsoc", "UpRatioLow", 1, 3), ("trip_unmet_mwh", "TripUnmet", 1, 2), ("setpoint_short_mwh", "SetShort", 1, 2),
                           ("setpoint_short_frac", "SetShortPct", 100, 1), ("dn_short_frac", "DnShortPct", 100, 1), ("up_committed_mean_mw", "UpCommitted", 1, 1),
                           ("up_delivered_mean_mw", "UpDelivered", 1, 1), ("soc_sd_mean", "SocSd", 1, 3), ("uv_pu_h", "Uv", 1, 2), ("nadir_mean_hz", "Nadir", 1e3, 1)]:
        setm(f"VehPPO{nm}", sc * np.mean([vmean(e, key) for e in P]), d)
    setm("VehNaivePPOTripUnmet", np.mean([vmean(e, "trip_unmet_mwh", "naive") for e in P]), 2)
    setm("VehNaivePPOTripUnmetPct", 100 * np.mean([vmean(e, "trip_unmet_mwh", "naive") for e in P]) / (2 * 2.7 * NF), 1)
    setm("VehPPOTripUnmetPct", 100 * np.mean([vmean(e, "trip_unmet_mwh") for e in P]) / (2 * 2.7 * NF), 1)
    setm("VehNaivePPOUpShortPct", 100 * np.mean([vmean(e, "up_short_frac", "naive") for e in P]), 1)
    setm("VehNaivePPOUpRatioEve", np.mean([vmean(e, "up_ratio_evening", "naive") for e in P]), 3)
    setm("VehNaivePPOCost", np.mean([vcost(e, "naive") for e in P]), 1)
    setm("VehPPOUvAgg", np.mean([vmean(e, "uv_pu_h", "aggregate") for e in P]), 2); setm("VehPPONadirAgg", 1e3 * np.mean([vmean(e, "nadir_mean_hz", "aggregate") for e in P]), 1)
    setm("VehPPOUpDeliveredPct", 100 * np.mean([vmean(e, "up_delivered_mean_mw") for e in P]) / np.mean([vmean(e, "up_committed_mean_mw") for e in P]), 1)
    setm("VehRedCostJMPC", 100 * (1 - np.mean([vcost(e, "vehicle") for e in P]) / vcost(VL["JMPC"], "vehicle")), 1)
    head = " & ".join(f"\\textbf{{{c}}}" for c in VC + ["PPO"])
    txt = ("\\begin{table*}[!t]\n\\caption{Vehicle-level validation on the 30 test days with three fleet draws per day (300 heterogeneous vehicles per feeder; "
           "closed loop, the controller keeps the aggregate interface). Upper rows: departure-aware allocation (the energy of every vehicle's next trip is "
           "protected, vehicles that leave within the hour give no upward reserve, and charging goes first to vehicles that still lack their trip energy). "
           "The committed reserve is the aggregate decision, the deliverable reserve is the sum of the per-vehicle headroom after the set-point "
           "allocation. Trip energy is unmet when a vehicle departs with less energy than its trip needs; the UC column gives the level of the fleet "
           "sampling itself. Lower rows: naive allocation in proportion to the headroom, protecting only vehicles that leave within the hour. "
           "UC dispatches no set-point and commits no reserve, so those rows are left blank. PPO values are means over five seeds ($\\pm$ standard deviation across seeds).}\n\\label{tab:vehicle}\n\\centering\n\\scriptsize\n"
           "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{l" + "c" * (len(VC) + 1) + "}\n\\toprule\n\\textbf{Quantity} & " + head + "\\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open(f"{OUT}/table_vehicle.tex", "w").write(txt)

# ---- robustness
if os.path.exists(f"{E}/robustness.json"):
    RO = json.load(open(f"{E}/robustness.json"))
    CASELAB = {"nominal": "Nominal (training conditions)", "forecast_mod": "Forecast error 5/15/10\\% (load/PV/avail.)",
               "forecast_large": "Forecast error 10/30/20\\%", "departure": "Unexpected departures (15\\%/h, 15--30\\% of fleet)",
               "delay_0.5s": "Droop delay 0.5 s", "delay_1.0s": "Droop delay 1.0 s", "inertia_0.7": "Inertia $\\times0.7$",
               "inertia_1.3": "Inertia $\\times1.3$", "damping_0.7": "Damping $\\times0.7$", "governor_slow": "$T_g,T_t\\times1.3$",
               "converter_0.5s": "$T_{\\mathrm{ev}}=0.5$ s", "delta_unobserved": "$\\delta$ replaced by 1 in the observation",
               "combined": "Combined: forecast 5/15/10\\%, departures 10\\%, delay 0.5 s, $T_{\\mathrm{ev}}=0.3$ s, inertia $\\times0.8$",
               "delay_0.5s_capped": "Droop delay 0.5 s, gain capped at 50 MW/Hz", "delay_1.0s_capped": "Droop delay 1.0 s, gain capped at 25 MW/Hz",
               "combined_capped": "Combined, gain capped at 50 MW/Hz"}
    CASENM = {"nominal": "Nominal", "forecast_mod": "ForecastMod", "forecast_large": "ForecastLarge", "departure": "Departure",
              "delay_0.5s": "DelayHalf", "delay_1.0s": "DelayOne", "inertia_0.7": "InertiaLow", "inertia_1.3": "InertiaHigh",
              "damping_0.7": "DampingLow", "governor_slow": "GovernorSlow", "converter_0.5s": "ConverterSlow",
              "delta_unobserved": "DeltaUnobserved", "combined": "Combined",
              "delay_0.5s_capped": "DelayHalfCapped", "delay_1.0s_capped": "DelayOneCapped", "combined_capped": "CombinedCapped"}
    def rmean(entries, key, sc=1):
        return sc * float(np.mean([d[key] for d in entries]))
    rows = []
    nomP = -10 * np.mean([d["reward"] for s_ in RO["nominal"]["PPO_seeds"] for d in s_]); nomJ = rmean(RO["nominal"]["JMPC"], "reward", -10)
    for case, r in RO.items():
        cj = rmean(r["JMPC"], "reward", -10); cr = rmean(r["RB"], "reward", -10)
        cp = np.array([rmean(s_, "reward", -10) for s_ in r["PPO_seeds"]])
        uvp = np.mean([rmean(s_, "uv_pu_h") for s_ in r["PPO_seeds"]]); nap = 1e3 * np.mean([rmean(s_, "nadir_mean_hz") for s_ in r["PPO_seeds"]])
        unp = np.mean([rmean(s_, "unmet_mwh") for s_ in r["PPO_seeds"]]); rqp = np.max([max(d["req_short_max_mwh"] for d in s_) for s_ in r["PPO_seeds"]])
        sdp = np.mean([rmean(s_, "soc_def_pct") for s_ in r["PPO_seeds"]])
        nm = CASENM[case]
        setm(f"Rob{nm}RB", cr, 1); setm(f"Rob{nm}JMPC", cj, 1); setm(f"Rob{nm}PPO", cp.mean(), 1); setm(f"Rob{nm}PPOSd", cp.std(ddof=1), 1)
        setm(f"Rob{nm}PPORisePct", 100 * (cp.mean() / nomP - 1), 1); setm(f"Rob{nm}JMPCRisePct", 100 * (cj / nomJ - 1), 1)
        setm(f"Rob{nm}RedJMPC", 100 * (1 - cp.mean() / cj), 1)
        setm(f"Rob{nm}PPOUv", uvp, 2); setm(f"Rob{nm}PPONadir", nap, 1); setm(f"Rob{nm}PPOUnmet", unp, 2); setm(f"Rob{nm}PPOReqShort", rqp, 3); setm(f"Rob{nm}PPOSocDef", sdp, 2)
        setm(f"Rob{nm}JMPCUv", rmean(r["JMPC"], "uv_pu_h"), 2); setm(f"Rob{nm}JMPCNadir", 1e3 * rmean(r["JMPC"], "nadir_mean_hz"), 1); setm(f"Rob{nm}JMPCUnmet", rmean(r["JMPC"], "unmet_mwh"), 2); setm(f"Rob{nm}JMPCSocDef", rmean(r["JMPC"], "soc_def_pct"), 2)
        rows.append(f"{CASELAB.get(case, case)} & {fmt(cr, 1)} & {fmt(cj, 1)} & {fmt(100 * (cj / nomJ - 1), 1)} & {fmt(cp.mean(), 1)} $\\pm$ {fmt(cp.std(ddof=1), 1)} & "
                    f"{fmt(100 * (cp.mean() / nomP - 1), 1)} & {fmt(uvp, 2)} & {fmt(nap, 1)} & {fmt(sdp, 2)} & {fmt(100 * (1 - cp.mean() / cj), 1)} \\\\")
    worst = max((k for k in RO if k != "nominal"), key=lambda k: float(mac[f"Rob{CASENM[k]}PPORisePct"]))
    mac["RobWorstCase"] = CASELAB[worst]; mac["RobWorstRise"] = mac[f"Rob{CASENM[worst]}PPORisePct"]
    # cases in which PPO is below JMPC
    mac["RobPPOBelowJMPCN"] = str(sum(float(mac[f"Rob{CASENM[k]}RedJMPC"]) > 0 for k in RO))
    mac["RobN"] = str(len(RO))
    txt = ("\\begin{table*}[!t]\n\\caption{Robustness on the 30 test days to conditions outside the training distribution. All perturbations act on the plant; "
           "PPO uses its trained weights and JMPC plans with the nominal model and the (perturbed) forecast. Costs are daily performance costs; "
           "the change columns are relative to the nominal case of the same controller; PPO values are the mean $\\pm$ standard deviation over five seeds. "
           "No case produces unmet driving energy; the terminal deficit is the mean residual against the projected requirement in SoC percentage points.}\n"
           "\\label{tab:robust}\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{p{5.6cm}ccccccccc}\n\\toprule\n"
           "\\textbf{Case} & \\textbf{RB} & \\textbf{JMPC} & \\textbf{Change} & \\textbf{PPO} & \\textbf{Change} & "
           "\\textbf{PPO UV} & \\textbf{PPO nadir} & \\textbf{PPO term.} & \\textbf{PPO vs. JMPC}\\\\\n"
           " & \\textbf{cost} & \\textbf{cost} & \\textbf{(\\%)} & \\textbf{cost} & \\textbf{(\\%)} & \\textbf{(p.u.$\\cdot$h)} & \\textbf{(mHz)} & \\textbf{def. (\\%)} & \\textbf{(\\% lower)}\\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open(f"{OUT}/table_robust.tex", "w").write(txt)

# ---- droop-loop stability scan (gain x delay boundary)
if os.path.exists(f"{E}/droop_stability.json"):
    DS = json.load(open(f"{E}/droop_stability.json"))
    rows = []
    for tau, r in DS.items():
        kb = r["k_boundary_mw_per_hz"]
        rows.append(f"{float(tau):.2f} & {'$>$300' if kb is None or kb >= 300 else fmt(kb, 0)} & {'--' if r['k_tau'] is None else ('$>$' + fmt(r['k_tau'], 0) if kb >= 300 else fmt(r['k_tau'], 0))} \\\\")
        nm = {"0.0": "Zero", "0.1": "PointOne", "0.2": "PointTwo", "0.3": "PointThree", "0.5": "Half", "0.75": "ThreeQ", "1.0": "One", "1.5": "OneHalf"}[tau]
        if kb is not None:
            setm(f"DroopKmax{nm}", kb, 0)
    setm("DroopKnomPPO", float(mac["TPPOReserveUpMeanMw"]) / 2 / 0.2, 0)  # per-area mean reserve / 0.2 Hz
    txt = ("\\begin{table}[!t]\n\\caption{Largest EV droop gain $K$ (MW/Hz per area) for which the delayed droop loop settles after a 2\\% load step "
           "in Area~1 (nominal LFC parameters, 25~MW committed reserve per area, 240~s window; scan step 5~MW/Hz). The gain cap of the robustness "
           "study, $K_{\\max}=25/\\tau_d$~MW/Hz, lies below the boundary at every delay tested.}\n\\label{tab:droop}\n\\centering\n\\scriptsize\n"
           "\\begin{tabular}{ccc}\n\\toprule\n\\textbf{Delay $\\tau_d$ (s)} & \\textbf{Boundary $K$ (MW/Hz)} & {\\bfseries $K\\tau_d$ (MW\\,s/Hz)}\\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{OUT}/table_droop.tex", "w").write(txt)

# ---- degradation
if os.path.exists(f"{E}/degradation.json"):
    DG = json.load(open(f"{E}/degradation.json"))
    DC = [c for c in ["UC", "RB", "DAO", "JDAO", "JMPC"] if c in DG]
    ROWS = [("Equivalent full cycles per day, scheduled", "efc_sched", 1, 3), ("Equivalent full cycles per day, regulation", "efc_reg", 1, 3),
            ("Equivalent full cycles per day, total", "efc", 1, 3), ("Largest daily SoC swing", "dod_max", 1, 3), ("Mean SoC", "soc_mean", 1, 3),
            ("Fade increment per day, total ($10^{-6}$\\,\\%)", "fade_upct", 1, 0), ("\\quad calendar part", "fade_cal_upct", 1, 0),
            ("\\quad scheduled-cycle part", "fade_cyc_upct", 1, 0), ("\\quad regulation-cycle part", "fade_reg_upct", 1, 0),
            ("Fade relative to calendar ageing alone", "fade_ratio_to_calendar", 1, 2)]
    rows = []
    for lab, k, sc, d in ROWS:
        cells = []
        for c in DC:
            v = np.mean([x[k] for x in DG[c]["test"]]) * sc; cells.append(fmt(v, d)); setm(f"Deg{c}{''.join(w.title() for w in k.split('_'))}", v, d)
        vs = [np.mean([x[k] for x in s_["test"]]) * sc for s_ in DG["PPO_seeds"]]
        cells.append(f"{fmt(np.mean(vs), d)} $\\pm$ {fmt(np.std(vs, ddof=1), d)}"); setm(f"DegPPO{''.join(w.title() for w in k.split('_'))}", np.mean(vs), d)
        rows.append(lab + " & " + " & ".join(cells) + " \\\\")
    for c in DC:
        setm(f"DegPPOvs{c}FadePct", 100 * (float(mac["DegPPOFadeUpct"]) / float(mac[f"Deg{c}FadeUpct"]) - 1), 1)
        setm(f"DegPPOvs{c}EfcPct", 100 * (float(mac["DegPPOEfc"]) / float(mac[f"Deg{c}Efc"]) - 1), 1)
    setm("DegPPORegSharePct", 100 * float(mac["DegPPOEfcReg"]) / float(mac["DegPPOEfc"]), 1)
    setm("DegPPORegFadeSharePct", 100 * float(mac["DegPPOFadeRegUpct"]) / float(mac["DegPPOFadeUpct"]), 1)
    setm("DegPPOYearPct", float(mac["DegPPOFadeUpct"]) * 365 / 1e6, 3); setm("DegUCYearPct", float(mac["DegUCFadeUpct"]) * 365 / 1e6, 3)
    setm("DegJMPCYearPct", float(mac["DegJMPCFadeUpct"]) * 365 / 1e6, 3)
    head = " & ".join(f"\\textbf{{{c}}}" for c in DC + ["PPO"])
    txt = ("\\begin{table*}[!t]\n\\caption{Battery degradation account on the test days (per representative feeder fleet, mean over days and areas). "
           "Equivalent full cycles count the battery-side throughput of the set-points and of the gross regulation energy. The fade increment is the "
           "semi-empirical cycle-counting model of \\cite{Xu2018} applied to the hourly SoC trajectory (rainflow) with the regulation energy of each hour "
           "represented as 60 shallow cycles, at 25~$^\\circ$C; it is reported in millionths of a percent of capacity per day and relative to the calendar "
           "ageing of a fleet that is not cycled at all. PPO values are the mean $\\pm$ standard deviation over five seeds.}\n\\label{tab:degradation}\n"
           "\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{l" + "c" * (len(DC) + 1) + "}\n\\toprule\n\\textbf{Quantity} & " + head +
           "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open(f"{OUT}/table_degradation.tex", "w").write(txt)

# ---- feeder loss swing caused by the schedule (for the LFC operating-point statement)
sw = []
for c in CTRL:
    runs = ppo if c == "PPO" else [base[c]]
    for r in runs:
        for d in r["test"]:
            pass
# hourly losses are not stored per hour in the daily records; use the traces of the representative day for all controllers
loss_sw = max(np.ptp([r["loss_mw"].sum() * NF for r in tr[c]]) for c in tr)
setm("LossSwingMW", loss_sw, 1); setm("LossSwingPu", loss_sw / 500.0, 4)
# timing
if os.path.exists(f"{E}/timing.json"):
    TM = json.load(open(f"{E}/timing.json"))
    setm("JmpcTimePerDay", TM["JMPC"]["day_s"], 0); setm("JmpcPlanS", TM["JMPC"]["plan_s"], 0); setm("JmpcActMs", 1e3 * TM["JMPC"]["act_s"], 0)
    setm("JdaoPlanS", TM["JDAO"]["plan_s"], 0); setm("DaoPlanS", TM["DAO"]["plan_s"], 0)
    setm("PpoTimePerDay", 1e3 * TM["PPO"]["day_s"], 0); setm("PpoActMs", 1e3 * TM["PPO"]["act_s"], 2)

val = json.load(open("results/validation.json"))
setm("ValVmin", val["bfs_base_vmin_pu"], 4); setm("ValLoss", val["bfs_base_loss_kw"], 2)
mac["ValVerr"] = f"{val['bfs_vs_pandapower_max_abs_v_err_pu']:.1e}".replace("e-", "\\times10^{-") + "}"
setm("ValDfSim", val["lfc_noagc_df_ss_hz_sim"], 5); setm("ValDfTh", val["lfc_noagc_df_ss_hz_theory"], 5)
setm("ValTieSim", val["lfc_noagc_tie_ss_mw_sim"], 3); setm("ValTieTh", val["lfc_noagc_tie_ss_mw_theory"], 3)
setm("ValMode", val["inter_area_mode_hz_approx"], 2)

# ---- supplementary: all training runs
rows = []
for d in sorted(glob.glob("results/ppo_*_s*")):
    if not os.path.exists(f"{d}/meta.json"):
        continue
    meta = json.load(open(f"{d}/meta.json")); L = json.load(open(f"{d}/learning_curve.json"))
    st = np.array([l["step"] for l in L]); v = -10 * np.array([l["val_mean"] for l in L])
    first = v[st >= st[-1] - 50000][0]
    var = ", squash+gSDE" if meta["args"].get("squash") else (", squash only" if meta["args"].get("squash_only") else (", gSDE only" if meta["args"].get("gsde_only") else ""))
    rows.append(f"{os.path.basename(d)} & {meta['args']['steps']//1000}k & {json.dumps(meta['cfg']) if meta['cfg'] else 'nominal'}{var} & "
                f"{fmt(v[-1], 1)} & {fmt(v.min(), 1)} & {fmt(abs(v[-1]-first)/v[-1]*100, 1)} & {meta['wall_s']/60:.0f} \\\\")
body = "\n".join(rows).replace("_", "\\_").replace("{", "\\{").replace("}", "\\}").replace('"', "")
txt = ("\\begin{longtable}{llrrrrr}\n\\caption{All training runs (model version v4).}\\label{tab:s_runs}\\\\\n\\toprule\n"
       "\\textbf{Run} & \\textbf{Steps} & \\textbf{Config} & \\textbf{Final val. cost} & \\textbf{Best val. cost} & "
       "\\textbf{Change, last 50k (\\%)} & \\textbf{Wall (min)}\\\\\n\\midrule\n\\endhead\n" + body + "\n\\bottomrule\n\\end{longtable}\n")
open(f"{OUT}/table_s_runs.tex", "w").write(txt)
with open(f"{OUT}/macros.tex", "w") as f:
    for k_, v in sorted(mac.items()):
        f.write(f"\\newcommand{{\\{k_}}}{{{v}}}\n")
json.dump(mac, open(f"{OUT}/macros.json", "w"), indent=1)
print("macros", len(mac))
