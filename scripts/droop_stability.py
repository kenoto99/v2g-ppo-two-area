"""Stability scan of the delayed EV droop loop (two-area LFC, nominal parameters, 2% load step
in Area 1, 240 s window). For each pure delay tau the EV droop gain K (MW/Hz per area) is
increased until the response no longer settles (peak-to-peak frequency deviation in the last
20 s above 2 mHz, or larger than in the 100-120 s window, i.e. a growing oscillation). The scan gives the gain cap used in the robustness study
(K_max = 25 MW s/Hz / tau is below the boundary at every delay tested).
Usage: python scripts/droop_stability.py   (writes results/eval/droop_stability.json)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v2g.lfc import TwoAreaLFC

DT = 0.02
n = int(240 / DT); dPL = np.zeros((n, 2)); dPL[int(5 / DT):, 0] = 0.02
GAINS = np.arange(10.0, 301.0, 5.0)      # MW/Hz per area
RES = 25.0                               # committed reserve per area (MW); the gain cap binds below reserve/0.2 Hz
out = {}
for tau in [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]:
    kmax = None
    for K in GAINS:
        L = TwoAreaLFC(delay_s=tau, df_full_hz=RES / K, window_s=240.0)
        s = L.run(np.array([5.0, 4.0]), np.array([RES, RES]), dPL)
        tail = s["df_hz"][-int(20 / DT):, 0]; mid = s["df_hz"][int(100 / DT):int(120 / DT), 0]
        pp_t, pp_m = 1e3 * (tail.max() - tail.min()), 1e3 * (mid.max() - mid.min())
        if pp_t > 2.0 or (pp_t > 0.5 and pp_t > 1.2 * pp_m):
            break
        kmax = float(K)
    out[str(tau)] = dict(k_boundary_mw_per_hz=kmax, k_tau=None if (kmax is None or tau == 0) else kmax * tau)
    print(f"tau {tau:4.2f} s: largest stable K {kmax} MW/Hz, K*tau {out[str(tau)]['k_tau']}")
os.makedirs("results/eval", exist_ok=True)
json.dump(out, open("results/eval/droop_stability.json", "w"), indent=1)
