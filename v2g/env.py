"""Two-time-scale coordinated V2G environment (model version v4).

Slow layer (dt = 1 h, 24 steps): the agent sets, for each area, the V2G
active-power set-point fraction p_i and the share rho_i of the plugged-in
converter rating that it offers as frequency-regulation reserve. The
set-points are applied to an IEEE 33-bus feeder per area (AC power flow,
backward/forward sweep). The reserve sets the gain and the saturation of a
V2G droop loop inside a two-area LFC model that is simulated for a 60 s
disturbance window at 20 ms resolution in every hour (fast layer).

v4 adds three physical couplings that v3 lacked:
  * a dynamically enforced terminal-energy requirement: the set-point is
    projected so that the fleet can still reach the day's terminal energy
    target with the charging capacity that remains (a hard constraint,
    not a penalty), which also covers the driving energy of later hours;
  * a network-aware, asymmetric reserve: the upward (discharge) and the
    downward (charge) reserve are limited separately by the energy
    headroom, by the feeder voltage band and by the branch thermal rating
    under full activation on top of the schedule;
  * the degradation term counts the regulation throughput as well as the
    scheduled throughput.
Setting terminal_mode="soft" and reserve_network=False recovers the v3 model.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.signal import lfilter

from .feeder import RadialFeeder, I_BASE_KA, I_RATE_KA
from .lfc import TwoAreaLFC
from .profiles import sample_scenario

ENV_VERSION = "v4"   # v1: no regulation energy; v2: hour-extrapolated; v3: decomposed + exact
                     # sustained-activation headroom; v4: projected terminal energy, network-aware
                     # asymmetric reserve, regulation throughput in the degradation term

DEFAULT = dict(
    # EV fleet per representative feeder
    n_ev=300, charger_kw=7.4, battery_kwh=60.0, eta_ch=0.92, eta_dis=0.92,
    soc_min=0.20, soc_max=0.90, drive_kwh_day=9.0,
    ev_buses=([12, 16, 17, 31, 32], [15, 16, 17, 30, 31, 32]),  # 0-based
    pv_buses=([13, 17, 32], [15, 16, 17, 30, 31, 32]),
    pv_mw=(1.5, 4.2),
    n_feeders=25,                     # identical feeders per area
    p_base_mw=500.0, H0=(5.0, 4.0), inertia_pv_drop=(0.20, 0.35),
    step_pu=0.03, ou_sigma_pu=0.006, window_s=60.0,
    rho_max=0.6,
    v_lo=0.95, v_hi=1.05, i_load_max=1.0,     # voltage band and branch loading limit (fraction of rating)
    w_v=50.0, w_ov=1.0, w_f=4.0, w_tie=0.5, w_deg=0.05, w_term=1.0, w_unmet=100.0,
    reward_scale=0.1,
    start_hour=12,        # episode runs 12:00 -> 12:00 (next day)
    # Energy exchanged by the V2G droop loop (battery side, with efficiencies):
    #   "none"     : neglected (v1 model, diagnostic only)
    #   "window"   : the simulated 60 s window only
    #   "hour"     : window energy scaled by 3600/window (step event repeated every window)
    #   "fullhour" : exact 3600 s fast-layer simulation of the same hour (same step event,
    #                OU fluctuation continued with the same random stream)
    #   "decomposed": step-event window counted once plus the fluctuation-only window
    #                scaled to the remaining 59 minutes (cheap approximation of "fullhour")
    reg_energy_mode="decomposed",
    reg_energy_diag=False,   # also compute the exact full-hour energy for reporting in any mode
    # ---- v4 couplings
    terminal_mode="projected",   # "projected": hard dynamic terminal-energy requirement; "soft": v3 penalty only
    reserve_network=True,        # limit the reserve by the voltage band and the branch rating under activation
    deg_regulation=True,         # count regulation throughput in the degradation term
    obs_dist_scale=True,         # whether the disturbance-scale parameter is observed
    # ---- evaluation-time perturbations (all zero/off in training)
    forecast_err=(0.0, 0.0, 0.0),   # relative std of the load, PV and availability forecast errors seen by the agent
    departure_shock=0.0,            # probability per hour that an unexpected departure removes 15-30 % of the plugged-in fleet
    lfc=dict(),                     # overrides for the LFC parameters: D, Tg, Tt, Tev, T12, KI, delay_s
    inertia_scale=1.0,              # multiplies the inertia constants of both areas
    perturb_seed=0,
)


class V2GTwoAreaEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, split="train", scenario_list=None, seed=None):
        self.c = dict(DEFAULT, **(cfg or {}))
        c = self.c
        self.feeder = RadialFeeder()
        lk = dict(c["lfc"])
        self.lfc = TwoAreaLFC(p_base_mw=c["p_base_mw"], H=c["H0"], window_s=c["window_s"], **lk)
        self.lfc_long = TwoAreaLFC(p_base_mw=c["p_base_mw"], H=c["H0"], window_s=3600.0, **lk)
        self.split = split
        self.scenario_list = scenario_list
        self._sc_idx = 0
        self.rng = np.random.default_rng(seed)
        self.e_cap = c["n_ev"] * c["battery_kwh"] / 1e3          # MWh per feeder fleet
        self.p_rate_full = c["n_ev"] * c["charger_kw"] / 1e3     # MW per feeder fleet
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(20,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    # ------------------------------------------------------------------ helpers
    def _injections(self, i, t, p_ev_mw, sc=None):
        c, fd = self.c, self.feeder
        sc = sc or self.sc
        p = fd.p0 * sc["load"][i, t]
        q = fd.q0 * sc["load"][i, t]
        pvb = c["pv_buses"][i]
        p = p.copy()
        p[pvb] -= c["pv_mw"][i] * sc["pv"][i, t] / len(pvb)
        evb = c["ev_buses"][i]
        p[evb] -= p_ev_mw / len(evb)      # + discharge = injection
        return p, q

    def _base_case(self):
        """Forecast feeder voltages without V2G (what the agent and the benchmarks see)."""
        self.v0 = np.zeros((2, 24, 2))
        for i in range(2):
            for t in range(24):
                vm, _ = self.feeder.solve(*self._injections(i, t, 0.0, self.fc))
                self.v0[i, t] = vm[1:].min(), vm[1:].max()

    def _drive_energy(self, sc):
        c = self.c
        away = 1.0 - sc["avail"]
        w = away / away.sum(axis=1, keepdims=True)
        return w * c["n_ev"] * c["drive_kwh_day"] / 1e3   # MWh per hour, per feeder fleet

    def _make_forecast(self):
        """Forecast copy of the scenario (perfect unless forecast_err or departure_shock is set).
        The truth is self.sc; the agent, RB, DAO and JMPC see self.fc."""
        c, sc = self.c, self.sc
        fe = c["forecast_err"]
        if not any(fe) and c["departure_shock"] == 0.0:
            self.fc = sc
            return
        r = np.random.default_rng([sc["seed"], 97, c["perturb_seed"]])
        fc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sc.items()}
        # forecast errors: the agent sees a noisy forecast, the plant runs on the truth
        fc["load"] = sc["load"] * (1 + fe[0] * r.standard_normal(sc["load"].shape)).clip(0.5, 1.5)
        fc["pv"] = (sc["pv"] * (1 + fe[1] * r.standard_normal(sc["pv"].shape))).clip(0.0, 1.0)
        fc["avail"] = (sc["avail"] * (1 + fe[2] * r.standard_normal(sc["avail"].shape))).clip(0.02, 0.95)
        if c["departure_shock"] > 0.0:
            # unexpected departures: the truth has fewer plugged-in vehicles than forecast in random hours
            shock = r.random((2, 24)) < c["departure_shock"]
            frac = r.uniform(0.15, 0.30, (2, 24))
            avail_true = np.where(shock, sc["avail"] * (1 - frac), sc["avail"])
            fc["avail"] = np.where(shock, sc["avail"], fc["avail"])     # forecast = pre-shock availability
            sc["avail"] = avail_true
        self.fc = fc

    def _disturbance(self, t, lfc=None, with_step=True):
        """Reproducible per (scenario, hour): step in one area + OU fluctuation.
        With the full-hour LFC instance the first 60 s are identical to the window.
        with_step=False returns the fluctuating component alone (same random stream)."""
        c, sc = self.c, self.sc
        lfc = lfc or self.lfc
        r = np.random.default_rng([sc["seed"], t])
        n, dt = lfc.n, lfc.dt
        d = np.zeros((n, 2))
        area = r.integers(2)
        mag = c["step_pu"] * sc["dist_scale"] * r.uniform(0.5, 1.0) * r.choice([-1.0, 1.0])
        if with_step:
            d[int(2.0 / dt):, area] += mag
        tau = 10.0
        for i in range(2):
            sig = c["ou_sigma_pu"] * (0.3 + 2.0 * sc["pv"][i, t] * (1.2 - sc["cloud"][i]))
            w = r.standard_normal(n)
            a = np.exp(-dt / tau); b = sig * np.sqrt(1 - a * a)
            d[:, i] += lfilter([b], [1.0, -a], w)   # Ornstein-Uhlenbeck process
        return d

    def _inertia(self, t):
        c = self.c
        return np.array(c["H0"]) * (1 - np.array(c["inertia_pv_drop"]) * self.sc["pv"][:, t]) * c["inertia_scale"]

    def _obs(self):
        t = self.h
        fc, c = self.fc, self.c
        h = 2 * np.pi * (t + 0.5) / 24
        H = np.array(c["H0"]) * (1 - np.array(c["inertia_pv_drop"]) * fc["pv"][:, t])
        k = min(self.t, 23)
        margin = (self.e - self.e_req_end[:, k]) / self.e_cap          # energy above the terminal requirement
        o = [np.sin(h), np.cos(h), fc["load"][0, t], fc["load"][1, t], fc["pv"][0, t], fc["pv"][1, t],
             fc["avail"][0, t] * fc["participation"][0], fc["avail"][1, t] * fc["participation"][1],
             (self.soc[0] - 0.55) / 0.2, (self.soc[1] - 0.55) / 0.2,
             (self.v0[0, t, 0] - 1) / 0.05, (self.v0[0, t, 1] - 1) / 0.05,
             (self.v0[1, t, 0] - 1) / 0.05, (self.v0[1, t, 1] - 1) / 0.05,
             H[0] / c["H0"][0], H[1] / c["H0"][1],
             fc["dist_scale"] if c["obs_dist_scale"] else 1.0, (24 - self.t) / 24,
             margin[0] / 0.2, margin[1] / 0.2]
        return np.asarray(o, np.float32)

    # ------------------------------------------------------------------ terminal-energy requirement
    def terminal_requirement(self, sc, e_target):
        """Backward recursion of the energy that must be held at the end of every episode hour so
        that the terminal target e_target (MWh per feeder) is still reachable with the charging
        capacity of the remaining plugged-in hours, after the driving energy of those hours.
        Returns e_req_end[2, 24] indexed by episode step."""
        c = self.c
        p_rate = self.p_rate_full * sc["avail"] * sc["participation"][:, None]     # [2, 24] by clock hour
        e_drive = self._drive_energy(sc)
        req = np.zeros((2, 24))
        nxt = np.asarray(e_target, float).copy()
        for k in range(23, -1, -1):
            t = (k + c["start_hour"]) % 24
            req[:, k] = np.maximum(nxt, c["soc_min"] * self.e_cap)
            # energy needed at the START of hour k: cover driving of hour k, minus what can be charged in hour k
            nxt = req[:, k] + e_drive[:, t] - c["eta_ch"] * p_rate[:, t]
        return np.minimum(req, c["soc_max"] * self.e_cap)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.scenario_list is not None:
            self.sc = self.scenario_list[self._sc_idx % len(self.scenario_list)]
            self._sc_idx += 1
        else:
            self.sc = sample_scenario(self.rng, self.split)
        self.sc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.sc.items()}
        self._make_forecast()
        self.t = 0
        self.h = self.c["start_hour"]
        self.soc = np.array(self.sc["soc0"], float)
        self.e = self.soc * self.e_cap
        self._base_case()
        self.e_drive = self._drive_energy(self.sc)
        self.e_target = np.array(self.sc.get("soc_target", self.sc["soc0"]), float) * self.e_cap
        # the requirement is planned on the forecast (what a real aggregator would have)
        self.e_req_end = self.terminal_requirement(self.fc, self.e_target)
        return self._obs(), {}

    def decode(self, a):
        raw = np.asarray(a, float)
        a = np.clip(raw, -1.0, 1.0)  # explicit bound before use
        self._raw_clip = np.abs(raw) > 1.0 + 1e-12   # raw-action clipping, per component
        p = a[:2]
        rho = self.c["rho_max"] * (a[2:] + 1.0) / 2.0
        return p, rho

    # ---- energy feasibility ------------------------------------------------------------
    def power_limits(self, i, e_after_drive, p_rate, e_floor):
        """Discharge and charge power that keep the hour's energy inside [e_floor, E_max], and the
        charging power that is required when the energy is already below e_floor."""
        c = self.c
        p_dis_av = max(0.0, min(p_rate, (e_after_drive - e_floor) * c["eta_dis"]))
        p_ch_av = max(0.0, min(p_rate, (c["soc_max"] * self.e_cap - e_after_drive) / c["eta_ch"]))
        p_ch_req = max(0.0, min(p_rate, (e_floor - e_after_drive) / c["eta_ch"]))
        return p_dis_av, p_ch_av, p_ch_req

    def _reserve_headroom(self, p_set, p_rate, rho, e_after_drive, e_floor):
        """Largest upward and downward reserve such that (a) |p_set| + R <= p_rate and (b) a full
        one-directional activation of R sustained for the whole hour keeps the stored energy
        inside [e_floor, E_max], with the efficiency of each path accounted for exactly:
        upward activation first reduces charging (saves eta_ch per MWh) and then discharges
        (costs 1/eta_dis per MWh); downward activation first reduces discharging (saves
        1/eta_dis per MWh) and then charges (adds eta_ch per MWh). Returns (r_up, r_dn)."""
        c = self.c
        pd, pc = max(p_set, 0.0), max(-p_set, 0.0)
        e_sched = e_after_drive - pd / c["eta_dis"] + pc * c["eta_ch"]      # energy after the schedule
        A = e_sched - e_floor                                               # room above the floor
        B = c["soc_max"] * self.e_cap - e_sched                             # room below the ceiling
        if A <= 0.0:
            r_up = 0.0
        elif A / c["eta_ch"] <= pc:
            r_up = A / c["eta_ch"]
        else:
            r_up = pc + c["eta_dis"] * (A - c["eta_ch"] * pc)
        if B <= 0.0:
            r_dn = 0.0
        elif c["eta_dis"] * B <= pd:
            r_dn = c["eta_dis"] * B
        else:
            r_dn = pd + (B - pd / c["eta_dis"]) / c["eta_ch"]
        cap = max(0.0, min(rho * p_rate, p_rate - abs(p_set)))
        return max(0.0, min(cap, r_up)), max(0.0, min(cap, r_dn))

    def _reserve_network(self, i, t, p_set, r_up, r_dn, sc=None, n_bisect=7):
        """Largest reserve in each direction whose full activation on top of the schedule keeps
        the feeder inside the voltage band and below the branch rating (bisection on the AC
        power flow, monotone on a radial feeder). A direction whose constraint is already
        violated at the schedule gets no reserve."""
        c = self.c
        vlo, vhi, imax = c["v_lo"], c["v_hi"], c["i_load_max"]

        def ok_dn(r):   # downward activation = more charging: lower voltages, more current
            vmin, vmax, il = self.feeder.limits(*self._injections(i, t, p_set - r, sc))
            return vmin >= vlo - 1e-9 and il <= imax + 1e-9

        def ok_up(r):   # upward activation = more discharging: higher voltages, reverse current
            vmin, vmax, il = self.feeder.limits(*self._injections(i, t, p_set + r, sc))
            return vmax <= vhi + 1e-9 and il <= imax + 1e-9

        out = []
        for r, ok in ((r_up, ok_up), (r_dn, ok_dn)):
            if r <= 0.0 or ok(r):
                out.append(r)
                continue
            if not ok(0.0):
                out.append(0.0)
                continue
            lo, hi = 0.0, r
            for _ in range(n_bisect):
                mid = 0.5 * (lo + hi)
                if ok(mid):
                    lo = mid
                else:
                    hi = mid
            out.append(lo)
        return out[0], out[1]

    def _activation_energy(self, p_set, r):
        """Battery energy change (MWh) of a full upward and a full downward activation of the
        reserve r sustained for one hour on top of the set-point p_set (same path logic as
        _reserve_headroom)."""
        c = self.c
        pd, pc = max(p_set, 0.0), max(-p_set, 0.0)
        up = -(c["eta_ch"] * min(r, pc) + max(r - pc, 0.0) / c["eta_dis"])
        dn = min(r, pd) / c["eta_dis"] + max(r - pd, 0.0) * c["eta_ch"]
        return up, dn

    @staticmethod
    def regulation_energy(pev_mw, dt):
        """Grid-side energy of the droop loop in one window (MWh, >= 0 each):
        delivered to the grid (discharge) and absorbed from the grid (charge)."""
        e_out = np.sum(np.maximum(pev_mw, 0.0), axis=0) * dt / 3600.0
        e_in = np.sum(np.maximum(-pev_mw, 0.0), axis=0) * dt / 3600.0
        return e_out, e_in

    def dispatch(self, p, rho, e, k, sc=None, fc=None):
        """Map the decision (p, rho) at episode step k with fleet energy e (MWh per feeder) to the
        applied set-point and the feasible asymmetric reserve, using the scenario sc for the
        plant (availability, driving) and the feeder, and fc for the planned terminal
        requirement. Shared by step() and by the model-based benchmarks. Returns a dict."""
        c = self.c
        sc = sc or self.sc
        t = (k + c["start_hour"]) % 24
        e_drive = self._drive_energy(sc)[:, t] if sc is not self.sc else self.e_drive[:, t]
        p_rate = self.p_rate_full * sc["avail"][:, t] * sc["participation"]
        floor = np.full(2, c["soc_min"] * self.e_cap)
        if c["terminal_mode"] == "projected":
            floor = np.maximum(floor, self.e_req_end[:, k])
        p_set = np.zeros(2); r_up = np.zeros(2); r_dn = np.zeros(2); proj = np.zeros(2, bool)
        proj_term = np.zeros(2, bool); p_dis_av = np.zeros(2); p_ch_av = np.zeros(2)
        r_up_e = np.zeros(2); r_dn_e = np.zeros(2)
        for i in range(2):
            ead = e[i] - e_drive[i]
            p_dis_av[i], p_ch_av[i], p_ch_req = self.power_limits(i, ead, p_rate[i], floor[i])
            req = p[i] * (1 - rho[i]) * p_rate[i]
            ps = np.clip(req, -p_ch_av[i], p_dis_av[i])
            if p_ch_req > 0.0:                       # below the requirement: charging is forced
                ps = min(ps, -p_ch_req)
            # the physical projection of v3 (charger rating, SoC limits) and the terminal projection
            pd_phys, pch_phys, _ = self.power_limits(i, ead, p_rate[i], c["soc_min"] * self.e_cap)
            ps_phys = np.clip(req, -pch_phys, pd_phys)
            proj[i] = abs(req - ps_phys) > 1e-6
            proj_term[i] = abs(ps - ps_phys) > 1e-6
            p_set[i] = ps
            r_up_e[i], r_dn_e[i] = self._reserve_headroom(ps, p_rate[i], rho[i], ead, floor[i])
            if c["reserve_network"]:
                r_up[i], r_dn[i] = self._reserve_network(i, t, ps, r_up_e[i], r_dn_e[i], sc)
            else:
                r_up[i], r_dn[i] = r_up_e[i], r_dn_e[i]
        return dict(p_set=p_set, r_up=r_up, r_dn=r_dn, r_up_e=r_up_e, r_dn_e=r_dn_e, proj=proj,
                    proj_term=proj_term, p_dis_av=p_dis_av, p_ch_av=p_ch_av, p_rate=p_rate,
                    floor=floor, e_drive=e_drive, t=t)

    def step(self, action):
        c, sc = self.c, self.sc
        t = self.h  # clock hour used to index profiles
        p, rho = self.decode(action)
        info = dict(hour=t, step=self.t)
        d = self.dispatch(p, rho, self.e, self.t)
        p_set, r_up, r_dn = d["p_set"], d["r_up"], d["r_dn"]
        p_dis_av, p_ch_av, p_rate, proj = d["p_dis_av"], d["p_ch_av"], d["p_rate"], d["proj"]
        res = 0.5 * (r_up + r_dn)                      # mean reserve, for reporting
        # ---- slow layer: AC power flow per area (true scenario)
        vio = np.zeros(2); vmin = np.zeros(2); vmax = np.zeros(2); loss = np.zeros(2)
        under = np.zeros(2); over = np.zeros(2); iload = np.zeros(2)
        for i in range(2):
            vm, ls, ib = self.feeder.branch_currents(*self._injections(i, t, p_set[i]))
            v = vm[1:]
            under[i] = np.sum(np.maximum(0, c["v_lo"] - v)); over[i] = np.sum(np.maximum(0, v - c["v_hi"]))
            vio[i] = under[i] + c["w_ov"] * over[i]
            vmin[i], vmax[i], loss[i] = v.min(), v.max(), ls
            iload[i] = ib.max()
            info[f"v{i+1}"] = vm
        iload = iload * I_BASE_KA / I_RATE_KA
        # ---- fast layer: two-area LFC with asymmetric V2G droop
        H = self._inertia(t)
        nf = c["n_feeders"]
        sim = self.lfc.run(H, r_up * nf, self._disturbance(t), r_dn * nf)
        fm = TwoAreaLFC.metrics(sim, self.lfc.dt)
        # ---- regulation energy of the droop loop (per feeder fleet)
        pev_f = sim["pev_mw"] / nf                       # per-feeder droop power (MW)
        e_out_w, e_in_w = self.regulation_energy(pev_f, self.lfc.dt)
        mode = c["reg_energy_mode"]
        long = None
        if mode == "fullhour" or c["reg_energy_diag"]:
            long = self.lfc_long.run(H, r_up * nf, self._disturbance(t, self.lfc_long), r_dn * nf)
            pev_long = long["pev_mw"] / nf
            e_out_h, e_in_h = self.regulation_energy(pev_long, self.lfc_long.dt)
            lim = np.where(long["pev_mw"] >= 0, (r_up * nf)[None, :], (r_dn * nf)[None, :])
            sat_frac = float(np.mean(np.abs(long["pev_mw"]) >= 0.999 * np.maximum(lim, 1e-9))
                             ) if np.any(r_up + r_dn > 0) else 0.0
        # fluctuation-only window (no step event), same random stream
        sim_ou = self.lfc.run(H, r_up * nf, self._disturbance(t, with_step=False), r_dn * nf)
        e_out_ou, e_in_ou = self.regulation_energy(sim_ou["pev_mw"] / nf, self.lfc.dt)
        n_rest = 3600.0 / (self.lfc.n * self.lfc.dt) - 1.0
        e_out_d, e_in_d = e_out_w + n_rest * e_out_ou, e_in_w + n_rest * e_in_ou
        if mode == "fullhour":
            e_out, e_in = e_out_h, e_in_h
        elif mode == "decomposed":
            e_out, e_in = e_out_d, e_in_d
        else:
            scale = {"hour": 3600.0 / (self.lfc.n * self.lfc.dt), "window": 1.0, "none": 0.0}[mode]
            e_out, e_in = e_out_w * scale, e_in_w * scale
        de_reg = -e_out / c["eta_dis"] + c["eta_ch"] * e_in   # battery-side, MWh
        # design guarantee for sustained one-directional activation of the full reserve for 1 h
        e_sched = self.e - self.e_drive[:, t] + np.array([(-max(x, 0) / c["eta_dis"] + max(-x, 0) * c["eta_ch"]) for x in p_set])
        d_up = np.array([self._activation_energy(p_set[i], r_up[i])[0] for i in range(2)])   # <= 0
        d_dn = np.array([self._activation_energy(p_set[i], r_dn[i])[1] for i in range(2)])   # >= 0
        sust_lo = (np.maximum(e_sched, d["floor"]) + d_up) - d["floor"]                      # >= 0 required
        sust_hi = c["soc_max"] * self.e_cap - (e_sched + d_dn)                               # >= 0 required
        # ---- feasibility audit of scheduled power + droop response (per feeder)
        p_tot_max = p_set + pev_f.max(axis=0); p_tot_min = p_set + pev_f.min(axis=0)
        pw_excess = np.maximum(np.maximum(p_tot_max - p_dis_av, -p_ch_av - p_tot_min), 0.0)
        res_excess = np.maximum(np.maximum(pev_f.max(axis=0) - r_up, -pev_f.min(axis=0) - r_dn), 0.0)
        # ---- energy update (per feeder fleet)
        unmet = np.zeros(2); e_viol = np.zeros(2); req_short = np.zeros(2)
        e_before = self.e.copy()
        for i in range(2):
            pd, pc = max(p_set[i], 0.0), max(-p_set[i], 0.0)
            self.e[i] += -pd / c["eta_dis"] + pc * c["eta_ch"] - self.e_drive[i, t] + de_reg[i]
            if self.e[i] < c["soc_min"] * self.e_cap - 1e-9:
                short = c["soc_min"] * self.e_cap - self.e[i]
                # driving shortfall is unmet mobility energy; anything caused by
                # regulation would be an infeasibility of the reserve design
                drive_short = max(0.0, c["soc_min"] * self.e_cap - (e_before[i] - pd / c["eta_dis"]
                                  + pc * c["eta_ch"] - self.e_drive[i, t]))
                unmet[i] = min(short, drive_short)
                e_viol[i] = short - unmet[i] if short - unmet[i] > 1e-9 else 0.0
                self.e[i] = c["soc_min"] * self.e_cap
            elif self.e[i] > c["soc_max"] * self.e_cap + 1e-9:
                e_viol[i] = self.e[i] - c["soc_max"] * self.e_cap
                self.e[i] = c["soc_max"] * self.e_cap
            req_short[i] = max(0.0, self.e_req_end[i, self.t] - self.e[i])   # shortfall against the requirement
        self.soc = self.e / self.e_cap
        thr_sched = np.abs(p_set) / self.e_cap * 100.0
        thr_reg = (e_out + e_in) / self.e_cap * 100.0
        thr = thr_sched + (thr_reg if c["deg_regulation"] else 0.0)
        cost_v = c["w_v"] * vio.sum()
        cost_f = c["w_f"] * np.sum(fm["nadir_hz"] / 0.1) + c["w_tie"] * fm["tie_rms_mw"] / 10.0
        cost_d = c["w_deg"] * thr.sum()
        cost_u = c["w_unmet"] * unmet.sum() / self.e_cap
        self.t += 1
        done = self.t >= 24
        self.h = (self.t + c["start_hour"]) % 24
        cost_t = 0.0
        if done:
            cost_t = c["w_term"] * np.sum(np.maximum(0.0, self.e_target / self.e_cap - self.soc)) * 100
        cost = cost_v + cost_f + cost_d + cost_u + cost_t
        info.update(p_set_mw=p_set, rho=rho, reserve_mw_area=res * nf,
                    reserve_up_mw_area=r_up * nf, reserve_dn_mw_area=r_dn * nf,
                    reserve_up_energy_mw_area=d["r_up_e"] * nf, reserve_dn_energy_mw_area=d["r_dn_e"] * nf,
                    clip=proj, raw_clip=self._raw_clip.copy(), proj=proj, proj_term=d["proj_term"],
                    e_req_end_mwh=self.e_req_end[:, self.t - 1].copy(), req_short_mwh=req_short,
                    iload=iload,
                    reg_out_mwh_w=e_out_w * nf, reg_in_mwh_w=e_in_w * nf,          # area level, 60 s window
                    reg_batt_mwh=de_reg * nf, reg_batt_mwh_w=(-e_out_w / c["eta_dis"] + c["eta_ch"] * e_in_w) * nf,
                    sched_batt_mwh=np.array([(-max(x, 0) / c["eta_dis"] + max(-x, 0) * c["eta_ch"]) for x in p_set]) * nf,
                    pw_excess_mw=pw_excess, res_excess_mw=res_excess, e_viol_mwh=e_viol,
                    sust_margin_lo_mwh=sust_lo, sust_margin_hi_mwh=sust_hi,
                    reg_batt_mwh_hour=(-e_out_w * 3600.0 / (self.lfc.n * self.lfc.dt) / c["eta_dis"]
                                       + c["eta_ch"] * e_in_w * 3600.0 / (self.lfc.n * self.lfc.dt)) * nf,
                    reg_batt_mwh_full=((-e_out_h / c["eta_dis"] + c["eta_ch"] * e_in_h) * nf) if long is not None else None,
                    reg_gross_mwh_full=((e_out_h + e_in_h) * nf) if long is not None else None,
                    reg_gross_mwh_w=(e_out_w + e_in_w) * nf,
                    reg_batt_mwh_dec=(-e_out_d / c["eta_dis"] + c["eta_ch"] * e_in_d) * nf,
                    reg_gross_mwh_dec=(e_out_d + e_in_d) * nf,
                    thr_sched_pct=thr_sched, thr_reg_pct=thr_reg,
                    sat_frac_full=sat_frac if long is not None else None,
                    pev_max_full=(np.abs(long["pev_mw"]).max(axis=0)) if long is not None else None,
                    e_before_mwh=e_before, e_after_mwh=self.e.copy(), e_drive_mwh=self.e_drive[:, t].copy(),
                    vmin=vmin, vmax=vmax, under=under, over=over, loss_mw=loss, soc=self.soc.copy(),
                    nadir_hz=fm["nadir_hz"], rms_hz=fm["rms_hz"], rocof=fm["rocof_hz_s"],
                    tie_rms_mw=fm["tie_rms_mw"], tie_max_mw=fm["tie_max_mw"], ace_rms=fm["ace_rms"],
                    unmet_mwh=unmet, p_rate_mw=p_rate,
                    cost=dict(v=cost_v, f=cost_f, d=cost_d, u=cost_u, t=cost_t))
        if getattr(self, "keep_traces", False):
            info["trace"] = sim
        obs = self._obs()
        return obs, -c["reward_scale"] * cost, done, False, info
