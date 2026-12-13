"""Benchmark controllers evaluated in the same environment as the PPO agent.

UC   : uncontrolled charging. Plugged-in EVs charge at full rate until SoC_max;
       no V2G and no frequency reserve.
RB   : conventional rule-based controller. Local volt-watt characteristic
       using the forecast feeder voltages, valley/PV charging for SoC
       restoration, and a fixed 30 % droop reserve.
DAO  : day-ahead optimisation with perfect foresight of load, PV and
       availability. Hourly set-points of each area are optimised over the
       24-h horizon with the AC power flow in the loop (voltage, throughput,
       unmet-energy and terminal-SoC costs); the droop reserve is fixed at 30 %
       and the frequency terms are not part of its objective (legacy benchmark
       of the first revision).
JMPC : joint surrogate-assisted model predictive control. At every hour the
       set-point AND the reserve share of both areas are re-optimised over the
       remaining horizon with the complete objective of the agent: voltage cost
       from an hourly AC power-flow surrogate, frequency cost from an hourly
       LFC surrogate (expected over the disturbance distribution), throughput
       including regulation throughput, unmet energy and the terminal term,
       with the same energy- and network-feasibility projections as the plant.
       JMPC(replan=False) executes the day-ahead plan open loop (JDAO).
All model-based controllers plan on the forecast copy of the scenario (env.fc)
and are executed on the truth (env.sc), exactly like the agent.
"""
import numpy as np
from numba import njit
from scipy.optimize import minimize
from .lfc import TwoAreaLFC


def rho_to_action(rho, rho_max):
    return 2.0 * rho / rho_max - 1.0


class Uncontrolled:
    name = "UC"

    def reset(self, env):
        pass

    def act(self, env):
        return np.array([-1.0, -1.0, -1.0, -1.0])


class RuleBased:
    name = "RB"

    def __init__(self, rho=0.3, v_on=0.965, v_full=0.94, vh_on=1.035, vh_full=1.05, soc_guard=0.40):
        self.rho, self.v_on, self.v_full, self.vh_on, self.vh_full = rho, v_on, v_full, vh_on, vh_full
        self.soc_guard = soc_guard

    def reset(self, env):
        pass

    def act(self, env):
        t = env.h
        p = np.zeros(2)
        for i in range(2):
            vmin, vmax = env.v0[i, t]
            up = np.clip((self.v_on - vmin) / (self.v_on - self.v_full), 0, 1)
            dn = np.clip((vmax - self.vh_on) / (self.vh_full - self.vh_on), 0, 1)
            p[i] = up - dn
            if p[i] == 0.0 and env.soc[i] < env.sc["soc0"][i] + 0.1:
                # SoC restoration: off-peak night charging or PV-hour charging
                if t < 6 or (i == 1 and 9 <= t < 15):
                    p[i] = -1.0
            if env.soc[i] < self.soc_guard:      # mobility-energy guard
                p[i] = min(p[i], 0.0)
        r = rho_to_action(self.rho, env.c["rho_max"])
        return np.array([p[0], p[1], r, r])


# ----------------------------------------------------------------------------- surrogates
NG, NR = 41, 9     # grid points of the voltage surrogate (per hour and area) and of the reserve surrogate


def build_surrogates(env, sc=None, seed=12345, lfc=None, inertia_scale=None):
    """Hourly surrogates of the slow and the fast layer, built on the forecast scenario.
    Voltage: cost, vmin, vmax and branch loading on a grid of fleet power per area and hour
    (AC power flow). Frequency: expected frequency cost and gross regulation energy per area
    on a grid of (R_area1, R_area2), averaged over the step location (either area) with the
    mean step magnitude and a fixed fluctuation sample; by the symmetry of the linear LFC
    model the table serves both signs of the step (upward reserves for a positive, downward
    reserves for a negative load step)."""
    c = env.c
    sc = sc or env.fc
    p_rate = env.p_rate_full * sc["avail"] * sc["participation"][:, None]          # [2, 24] clock hour
    pgrid = np.zeros((2, 24, NG)); vcost = np.zeros((2, 24, NG)); vmin = np.zeros((2, 24, NG))
    vmax = np.zeros((2, 24, NG)); iload = np.zeros((2, 24, NG))
    for i in range(2):
        for t in range(24):
            pm = env.p_rate_full
            pgrid[i, t] = np.linspace(-pm, pm, NG)
            for g in range(NG):
                vm_, vx_, il_ = env.feeder.limits(*env._injections(i, t, pgrid[i, t, g], sc))
                vm, _ = env.feeder.solve(*env._injections(i, t, pgrid[i, t, g], sc))
                v = vm[1:]
                vcost[i, t, g] = np.sum(np.maximum(0, c["v_lo"] - v)) + c["w_ov"] * np.sum(np.maximum(0, v - c["v_hi"]))
                vmin[i, t, g], vmax[i, t, g], iload[i, t, g] = vm_, vx_, il_
    rmax = c["rho_max"] * env.p_rate_full * c["n_feeders"]
    rgrid = np.linspace(0.0, rmax, NR)
    ftab = np.zeros((24, NR, NR)); gtab = np.zeros((24, NR, NR, 2))
    lfc = lfc or env.lfc
    isc = c["inertia_scale"] if inertia_scale is None else inertia_scale
    n, dt = lfc.n, lfc.dt
    r = np.random.default_rng(seed)
    ou = np.zeros((n, 2))
    for i in range(2):      # fixed fluctuation sample of the surrogate (scaled per hour below)
        w = r.standard_normal(n); a = np.exp(-dt / 10.0); b = np.sqrt(1 - a * a)
        from scipy.signal import lfilter
        ou[:, i] = lfilter([b], [1.0, -a], w)
    n_rest = 3600.0 / (n * dt) - 1.0
    for t in range(24):
        H = np.array(c["H0"]) * (1 - np.array(c["inertia_pv_drop"]) * sc["pv"][:, t]) * isc
        sig = c["ou_sigma_pu"] * (0.3 + 2.0 * sc["pv"][:, t] * (1.2 - np.asarray(sc["cloud"])))
        mag = c["step_pu"] * sc["dist_scale"] * 0.75
        for a_ in range(2):
            d = ou * sig[None, :]
            d[int(2.0 / dt):, a_] += mag
            d_ou = ou * sig[None, :]
            for u in range(NR):
                for v in range(NR):
                    R = np.array([rgrid[u], rgrid[v]])
                    sim = lfc.run(H, R, d)
                    fm = TwoAreaLFC.metrics(sim, dt)
                    ftab[t, u, v] += 0.5 * (c["w_f"] * np.sum(fm["nadir_hz"] / 0.1) + c["w_tie"] * fm["tie_rms_mw"] / 10.0)
                    e_o, e_i = env.regulation_energy(sim["pev_mw"] / c["n_feeders"], dt)
                    sim2 = lfc.run(H, R, d_ou)
                    e_o2, e_i2 = env.regulation_energy(sim2["pev_mw"] / c["n_feeders"], dt)
                    gtab[t, u, v] += 0.5 * ((e_o + e_i) + n_rest * (e_o2 + e_i2))
    return dict(pgrid=pgrid, vcost=vcost, vmin=vmin, vmax=vmax, iload=iload, rgrid=rgrid, ftab=ftab, gtab=gtab,
                p_rate=p_rate, e_drive=env._drive_energy(sc))


@njit(cache=True)
def _interp(xg, yg, x):
    n = xg.shape[0]
    if x <= xg[0]:
        return yg[0]
    if x >= xg[n - 1]:
        return yg[n - 1]
    j = int((x - xg[0]) / (xg[1] - xg[0]))
    if j >= n - 1:
        j = n - 2
    w = (x - xg[j]) / (xg[j + 1] - xg[j])
    return yg[j] * (1.0 - w) + yg[j + 1] * w


@njit(cache=True)
def _interp2(rg, tab, x, y):
    n = rg.shape[0]; h = rg[1] - rg[0]
    x = min(max(x, rg[0]), rg[n - 1]); y = min(max(y, rg[0]), rg[n - 1])
    i = min(int((x - rg[0]) / h), n - 2); j = min(int((y - rg[0]) / h), n - 2)
    u = (x - rg[i]) / h; v = (y - rg[j]) / h
    return (tab[i, j] * (1 - u) * (1 - v) + tab[i + 1, j] * u * (1 - v)
            + tab[i, j + 1] * (1 - u) * v + tab[i + 1, j + 1] * u * v)


@njit(cache=True)
def plan_cost(x, h, k0, e0, start_hour, pgrid, vcost, vmin, vmax, iload, rgrid, ftab, gtab, p_rate, e_drive,
              floor, e_target, e_cap, eta_ch, eta_dis, soc_min, soc_max, rho_max, nf, v_lo, v_hi, i_max,
              w_v, w_deg, w_unmet, w_term, deg_reg, net):
    """Cost of a plan x = [p(2h), rho(2h)] from episode step k0 with fleet energies e0, using the
    same dispatch logic as the plant (projection, energy headroom, network-aware reserve)."""
    e = e0.copy()
    cost = 0.0
    rup = np.zeros(2); rdn = np.zeros(2)
    for m in range(h):
        k = k0 + m
        t = (k + start_hour) % 24
        for i in range(2):
            p = min(max(x[m * 2 + i], -1.0), 1.0)
            rho = min(max(x[2 * h + m * 2 + i], 0.0), rho_max)
            pr = p_rate[i, t]
            ead = e[i] - e_drive[i, t]
            fl = floor[i, k]
            p_dis = max(0.0, min(pr, (ead - fl) * eta_dis))
            p_ch = max(0.0, min(pr, (soc_max * e_cap - ead) / eta_ch))
            p_req = max(0.0, min(pr, (fl - ead) / eta_ch))
            req = p * (1.0 - rho) * pr
            ps = min(max(req, -p_ch), p_dis)
            if p_req > 0.0:
                ps = min(ps, -p_req)
            pd = max(ps, 0.0); pc = max(-ps, 0.0)
            e_s = ead - pd / eta_dis + pc * eta_ch
            A = e_s - fl; B = soc_max * e_cap - e_s
            if A <= 0.0:
                r_up = 0.0
            elif A / eta_ch <= pc:
                r_up = A / eta_ch
            else:
                r_up = pc + eta_dis * (A - eta_ch * pc)
            if B <= 0.0:
                r_dn = 0.0
            elif eta_dis * B <= pd:
                r_dn = eta_dis * B
            else:
                r_dn = pd + (B - pd / eta_dis) / eta_ch
            cap = max(0.0, min(rho * pr, pr - abs(ps)))
            r_up = max(0.0, min(cap, r_up)); r_dn = max(0.0, min(cap, r_dn))
            if net:
                # upward: overvoltage and loading at ps + r; downward: undervoltage and loading at ps - r
                if r_up > 0.0:
                    if not (_interp(pgrid[i, t], vmax[i, t], ps + r_up) <= v_hi + 1e-9 and _interp(pgrid[i, t], iload[i, t], ps + r_up) <= i_max + 1e-9):
                        if not (_interp(pgrid[i, t], vmax[i, t], ps) <= v_hi + 1e-9 and _interp(pgrid[i, t], iload[i, t], ps) <= i_max + 1e-9):
                            r_up = 0.0
                        else:
                            lo = 0.0; hi = r_up
                            for _ in range(7):
                                mid = 0.5 * (lo + hi)
                                if _interp(pgrid[i, t], vmax[i, t], ps + mid) <= v_hi + 1e-9 and _interp(pgrid[i, t], iload[i, t], ps + mid) <= i_max + 1e-9:
                                    lo = mid
                                else:
                                    hi = mid
                            r_up = lo
                if r_dn > 0.0:
                    if not (_interp(pgrid[i, t], vmin[i, t], ps - r_dn) >= v_lo - 1e-9 and _interp(pgrid[i, t], iload[i, t], ps - r_dn) <= i_max + 1e-9):
                        if not (_interp(pgrid[i, t], vmin[i, t], ps) >= v_lo - 1e-9 and _interp(pgrid[i, t], iload[i, t], ps) <= i_max + 1e-9):
                            r_dn = 0.0
                        else:
                            lo = 0.0; hi = r_dn
                            for _ in range(7):
                                mid = 0.5 * (lo + hi)
                                if _interp(pgrid[i, t], vmin[i, t], ps - mid) >= v_lo - 1e-9 and _interp(pgrid[i, t], iload[i, t], ps - mid) <= i_max + 1e-9:
                                    lo = mid
                                else:
                                    hi = mid
                            r_dn = lo
            rup[i] = r_up * nf; rdn[i] = r_dn * nf
            cost += w_v * _interp(pgrid[i, t], vcost[i, t], ps)
            thr = abs(ps) / e_cap * 100.0
            cost += w_deg * thr
            e[i] = e_s
            if e[i] < soc_min * e_cap:
                cost += w_unmet * (soc_min * e_cap - e[i]) / e_cap
                e[i] = soc_min * e_cap
        # frequency cost: expected over the step sign (upward reserves for +, downward for -)
        cost += 0.5 * (_interp2(rgrid, ftab[t], rup[0], rup[1]) + _interp2(rgrid, ftab[t], rdn[0], rdn[1]))
        if deg_reg:
            for i in range(2):
                g = 0.5 * (_interp2(rgrid, gtab[t, :, :, i], rup[0], rup[1]) + _interp2(rgrid, gtab[t, :, :, i], rdn[0], rdn[1]))
                cost += w_deg * g / e_cap * 100.0
    for i in range(2):
        cost += w_term * max(0.0, (e_target[i] - e[i]) / e_cap) * 100.0
    return cost


class JMPC:
    """Joint surrogate-assisted MPC (replan=True) or its open-loop day-ahead plan JDAO (replan=False)."""

    def __init__(self, replan=True, maxiter_init=60, maxiter_replan=10, rho0=(0.1, 0.3, 0.5), n_restart=3, seed=0,
                 nominal_model=False):
        self.replan, self.mi, self.mr = replan, maxiter_init, maxiter_replan
        self.rho0 = (rho0,) if np.isscalar(rho0) else tuple(rho0)
        self.n_restart, self.seed = n_restart, seed
        self.nominal_model = nominal_model     # plan with the nominal LFC parameters even if the plant is perturbed
        self.name = "JMPC" if replan else "JDAO"
        self._cache = {}                       # day-ahead plans by scenario seed (identical inputs give identical plans)

    def _args(self, env, h, k0, e0):
        c, S = env.c, self.S
        return (h, k0, np.asarray(e0, float), c["start_hour"], S["pgrid"], S["vcost"], S["vmin"], S["vmax"], S["iload"],
                S["rgrid"], S["ftab"], S["gtab"], S["p_rate"], S["e_drive"], env.e_req_end if c["terminal_mode"] == "projected"
                else np.full((2, 24), c["soc_min"] * env.e_cap), env.e_target, env.e_cap, c["eta_ch"], c["eta_dis"],
                c["soc_min"], c["soc_max"], c["rho_max"], float(c["n_feeders"]), c["v_lo"], c["v_hi"], c["i_load_max"],
                c["w_v"], c["w_deg"], c["w_unmet"], c["w_term"], bool(c["deg_regulation"]), bool(c["reserve_network"]))

    def _solve(self, env, h, k0, e0, x0, maxiter):
        args = self._args(env, h, k0, e0)
        f = lambda x: plan_cost(x, *args)
        bounds = [(-1, 1)] * (2 * h) + [(0, env.c["rho_max"])] * (2 * h)
        res = minimize(f, x0, method="Powell", bounds=bounds, options=dict(maxiter=maxiter, xtol=1e-3, ftol=1e-5))
        return res.x, res.fun

    def reset(self, env):
        key = (env.sc["seed"], float(env.e[0]), float(env.e[1]), tuple(np.round(env.e_target, 9)))
        if key in self._cache:
            self.S, self.plan, self.plan_cost = self._cache[key]
            self.n_replan = 0
            return
        if self.nominal_model:
            lfc = TwoAreaLFC(p_base_mw=env.c["p_base_mw"], H=env.c["H0"], window_s=env.c["window_s"])
            self.S = build_surrogates(env, lfc=lfc, inertia_scale=1.0)
        else:
            self.S = build_surrogates(env)
        # multi-start day-ahead plan: rule-based schedules with several fixed reserve shares,
        # then random perturbations of the best plan (Powell finds local optima only)
        rb = RuleBased()
        best = (None, np.inf)
        for rho0 in self.rho0:
            x0 = np.zeros(4 * 24)
            for i in range(2):
                for k in range(24):
                    t = (k + env.c["start_hour"]) % 24
                    vmin, vmax = env.v0[i, t]
                    v = np.clip((rb.v_on - vmin) / (rb.v_on - rb.v_full), 0, 1) - np.clip((vmax - rb.vh_on) / (rb.vh_full - rb.vh_on), 0, 1)
                    if v == 0 and (t < 6 or (i == 1 and 9 <= t < 15)):
                        v = -0.6
                    x0[k * 2 + i] = v
                    x0[2 * 24 + k * 2 + i] = rho0
            x, f = self._solve(env, 24, 0, env.e, x0, self.mi)
            if f < best[1]:
                best = (x, f)
        r = np.random.default_rng([env.sc["seed"], self.seed])
        for _ in range(self.n_restart):
            x0 = best[0] + np.concatenate([0.2 * r.standard_normal(48), 0.1 * r.standard_normal(48)])
            x0[:48] = np.clip(x0[:48], -1, 1); x0[48:] = np.clip(x0[48:], 0, env.c["rho_max"])
            x, f = self._solve(env, 24, 0, env.e, x0, self.mi)
            if f < best[1]:
                best = (x, f)
        self.plan, self.plan_cost = best
        self.n_replan = 0
        self._cache[key] = (self.S, self.plan.copy(), self.plan_cost)

    def act(self, env):
        k = env.t
        h = 24 - k
        if self.replan and k > 0:
            # shift the previous plan and re-optimise the remaining horizon from the realised energy
            prev = self.plan
            hp = prev.shape[0] // 4
            x0 = np.concatenate([prev[2:2 * hp], prev[2 * hp + 2:]])
            self.plan, self.plan_cost = self._solve(env, h, k, env.e, x0, self.mr)
            self.n_replan += 1
        pl = self.plan
        hp = pl.shape[0] // 4
        m = k if not self.replan else 0
        p = pl[m * 2:m * 2 + 2]
        rho = pl[2 * hp + m * 2:2 * hp + m * 2 + 2]
        return np.array([p[0], p[1], rho_to_action(rho[0], env.c["rho_max"]), rho_to_action(rho[1], env.c["rho_max"])])


class DayAheadOpt:
    """Legacy day-ahead optimisation: set-points only, fixed reserve share, voltage/energy objective."""
    name = "DAO"

    def __init__(self, rho=0.3, maxiter=60):
        self.rho, self.maxiter = rho, maxiter
        self._cache = {}

    def _area_cost(self, env, i, p):
        c, fc = env.c, env.fc
        e = env.sc["soc0"][i] * env.e_cap
        cost = 0.0
        p_rate = env.p_rate_full * fc["avail"][i] * fc["participation"][i]
        e_drive = env._drive_energy(fc)
        for k in range(24):
            t = (k + c["start_hour"]) % 24
            ead = e - e_drive[i, t]
            fl = env.e_req_end[i, k] if c["terminal_mode"] == "projected" else c["soc_min"] * env.e_cap
            pdis, pch, preq = env.power_limits(i, ead, p_rate[t], fl)
            ps = np.clip(p[k] * (1 - self.rho) * p_rate[t], -pch, pdis)
            if preq > 0.0:
                ps = min(ps, -preq)
            vm, _ = env.feeder.solve(*env._injections(i, t, ps, fc))
            v = vm[1:]
            cost += c["w_v"] * (np.sum(np.maximum(0, c["v_lo"] - v)) + c["w_ov"] * np.sum(np.maximum(0, v - c["v_hi"])))
            cost += c["w_deg"] * abs(ps) / env.e_cap * 100
            e = ead - max(ps, 0) / c["eta_dis"] + max(-ps, 0) * c["eta_ch"]
            if e < c["soc_min"] * env.e_cap:
                cost += c["w_unmet"] * (c["soc_min"] * env.e_cap - e) / env.e_cap
                e = c["soc_min"] * env.e_cap
        cost += c["w_term"] * max(0.0, env.e_target[i] / env.e_cap - e / env.e_cap) * 100
        return cost

    def reset(self, env):
        key = (env.sc["seed"], float(env.e[0]), float(env.e[1]), tuple(np.round(env.e_target, 9)))
        if key in self._cache:
            self.plan = self._cache[key].copy()
            return
        self.plan = np.zeros((2, 24))
        rb = RuleBased(rho=self.rho)
        for i in range(2):
            x0 = np.zeros(24)
            for k in range(24):
                t = (k + env.c["start_hour"]) % 24
                vmin, vmax = env.v0[i, t]
                x0[k] = np.clip((rb.v_on - vmin) / (rb.v_on - rb.v_full), 0, 1) - \
                    np.clip((vmax - rb.vh_on) / (rb.vh_full - rb.vh_on), 0, 1)
                if x0[k] == 0 and (t < 6 or (i == 1 and 9 <= t < 15)):
                    x0[k] = -0.6
            res = minimize(lambda x: self._area_cost(env, i, x), x0, method="Powell",
                           bounds=[(-1, 1)] * 24, options=dict(maxiter=self.maxiter, xtol=1e-3, ftol=1e-4))
            self.plan[i] = res.x
        self._cache[key] = self.plan.copy()

    def act(self, env):
        r = rho_to_action(self.rho, env.c["rho_max"])
        return np.array([self.plan[0, env.t], self.plan[1, env.t], r, r])
