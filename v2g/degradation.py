"""Battery degradation accounting from the hourly fleet trajectory (post-processing).

Two measures are computed for every controller-day:

1. Equivalent full cycles (EFC): battery-side energy throughput divided by twice the
   fleet capacity, split into the scheduled part (set-points) and the regulation part
   (gross droop energy of the fast layer).

2. A semi-empirical capacity-fade increment following the cycle-counting model of
   Xu, Oudalov, Ulbig, Andersson and Kirschen, "Modeling of lithium-ion battery degradation for
   cell life assessment," IEEE Trans. Smart Grid, vol. 9, no. 2, pp. 1131-1140, 2018:
       L = 1 - alpha_sei exp(-beta_sei f_d) - (1 - alpha_sei) exp(-f_d),
       f_d = f_cal + f_cyc,  f_cal = k_t t S_sigma(mean SoC) S_T(T),
       f_cyc = sum_cycles n_i S_delta(DoD_i) S_sigma(SoC_i) S_T(T),
       S_delta(d) = (k_d1 d^k_d2 + k_d3)^-1,  S_sigma(s) = exp(k_s (s - s_ref)),
       S_T(T) = exp(k_T (T - T_ref) T_ref / T)   (T in K; 25 degC here, so S_T = 1).
   Cycles of the hourly fleet SoC trajectory are extracted by rainflow counting.
   The regulation energy of each hour is represented as 60 shallow cycles (one per
   minute-scale fluctuation window) of depth G_h / (2 x 60 x E_cap) at the mean SoC of
   the hour, where G_h is the gross regulation throughput of that hour. Under this
   model shallow cycles are more damaging per unit of throughput than deep ones
   (S_delta grows roughly with the square root of the depth), so this treatment is a
   conservative upper estimate of the regulation-induced fade.

The daily increment is reported as a fraction of the linearised cycle life: the
fade of one day as a multiple of the fade that the fleet accrues per day when it
only ages on the shelf at the same mean SoC (calendar-only reference), and as
micro-percent of capacity.
"""
import numpy as np

K = dict(k_d1=1.40e5, k_d2=-5.01e-1, k_d3=-1.23e5, k_s=1.04, s_ref=0.50, k_T=6.93e-2, T_ref=25.0,
         k_t=4.14e-10, alpha_sei=5.75e-2, beta_sei=121.0)


def rainflow(series):
    """Three-point rainflow counting. Returns a list of (range, mean, count) with count 1 or 0.5."""
    pts = [float(series[0])]
    for x in series[1:]:
        x = float(x)
        if len(pts) >= 2 and (pts[-1] - pts[-2]) * (x - pts[-1]) >= 0:
            pts[-1] = x          # continue the same slope
        else:
            pts.append(x)
    cycles = []
    stack = []
    for p in pts:
        stack.append(p)
        while len(stack) >= 3:
            x = abs(stack[-1] - stack[-2]); y = abs(stack[-2] - stack[-3])
            if x < y:
                break
            if len(stack) == 3:
                cycles.append((y, 0.5 * (stack[0] + stack[1]), 0.5)); stack.pop(0)
            else:
                cycles.append((y, 0.5 * (stack[-2] + stack[-3]), 1.0)); del stack[-3:-1]
    for i in range(len(stack) - 1):
        cycles.append((abs(stack[i + 1] - stack[i]), 0.5 * (stack[i + 1] + stack[i]), 0.5))
    return cycles


def s_delta(d):
    d = max(float(d), 1e-6)
    return 1.0 / (K["k_d1"] * d ** K["k_d2"] + K["k_d3"])


def s_sigma(s):
    return float(np.exp(K["k_s"] * (s - K["s_ref"])))


def fade_from_fd(fd):
    return 1.0 - K["alpha_sei"] * np.exp(-K["beta_sei"] * fd) - (1.0 - K["alpha_sei"]) * np.exp(-fd)


def day_degradation(soc_hourly, reg_gross_mwh_hourly, e_cap_mwh, p_sched_mw_hourly, eta=0.92, T_c=25.0):
    """One feeder fleet, one day. soc_hourly: 25 values (start + end of each hour) or 24 end-of-hour
    values; reg_gross_mwh_hourly: 24 gross regulation energies of the fleet (MWh, grid side);
    p_sched_mw_hourly: 24 set-points (MW, + discharge). Returns a dict."""
    soc = np.asarray(soc_hourly, float)
    g = np.asarray(reg_gross_mwh_hourly, float)
    p = np.asarray(p_sched_mw_hourly, float)
    # throughput at the battery (MWh)
    thr_sched = np.sum(np.where(p > 0, p / eta, -p * eta))
    thr_reg = np.sum(g) * (0.5 / eta + 0.5 * eta)          # half delivered, half absorbed on average
    efc_sched = thr_sched / (2 * e_cap_mwh); efc_reg = thr_reg / (2 * e_cap_mwh)
    # cycle fade of the hourly trajectory
    f_cyc = 0.0
    for rng_, mean_, n_ in rainflow(soc):
        if rng_ > 1e-6:
            f_cyc += n_ * s_delta(rng_) * s_sigma(mean_)
    # regulation micro-cycles
    f_reg = 0.0
    soc_mid = 0.5 * (soc[:-1] + soc[1:]) if len(soc) == 25 else soc
    for h in range(24):
        if g[h] > 0:
            d = g[h] / (2 * 60 * e_cap_mwh)
            f_reg += 60 * s_delta(d) * s_sigma(soc_mid[h])
    f_cal = K["k_t"] * 86400.0 * s_sigma(float(np.mean(soc)))
    fd = f_cal + f_cyc + f_reg
    # increments of capacity fade from a fresh cell (small-fd regime; reported in micro-percent)
    L = fade_from_fd(fd); L_cal = fade_from_fd(f_cal); L_nocyc = fade_from_fd(f_cal + f_cyc)
    return dict(efc_sched=efc_sched, efc_reg=efc_reg, efc=efc_sched + efc_reg,
                f_cal=f_cal, f_cyc=f_cyc, f_reg=f_reg, f_d=fd,
                fade_upct=L * 1e8, fade_cal_upct=L_cal * 1e8, fade_cyc_upct=(L_nocyc - L_cal) * 1e8,
                fade_reg_upct=(L - L_nocyc) * 1e8, fade_ratio_to_calendar=L / L_cal if L_cal > 0 else np.nan,
                dod_max=float(soc.max() - soc.min()), soc_mean=float(np.mean(soc)))
