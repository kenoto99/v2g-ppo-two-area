"""Vehicle-level fleet model used to validate the aggregate battery of the environment.

Each representative feeder carries n_ev individual vehicles with their own battery
capacity, charger rating, efficiency, initial SoC, plug-in pattern (departure and
arrival times) and trip energy. The expected plugged-in fraction of the sampled fleet
matches the aggregate availability profile of the scenario, and the mean capacity,
rating and daily trip energy match the aggregate parameters, so the only difference
to the aggregate model is the dispersion.

The aggregate set-point and reserve of a controller are allocated to the plugged-in
vehicles in proportion to their individual headroom (one pass of proportional
water-filling with per-vehicle caps). Energy leaves a vehicle when it returns from a
trip; a vehicle that departs with less energy than its trip needs records unmet
mobility energy. The deliverable reserve is the sum of the per-vehicle headroom that
remains after the set-point allocation, in power and in sustained energy, and it
excludes vehicles that depart within the hour (their energy is reserved for the trip).

VehicleLevelEnv replaces the aggregate energy state of V2GTwoAreaEnv by the vehicle
fleet in closed loop: the controller still sees the aggregate observation, the plant
runs on the vehicles.
"""
import numpy as np
from .env import V2GTwoAreaEnv, DEFAULT
from .lfc import TwoAreaLFC

FLEET = dict(
    cap_kwh=(40.0, 60.0, 80.0), cap_p=(0.25, 0.50, 0.25),          # mean 60 kWh
    rate_kw=(3.7, 7.4, 11.0), rate_p=(0.25, 0.50, 0.25),            # mean 7.375 kW
    soc0_sd=0.12, trip_cv=0.35, eta_sd=0.01,
)


def _logistic_params(area):
    # mirror of profiles.residential_availability / workplace_availability
    if area == 0:
        return dict(kind="res", dep=(7.5, 0.6), arr=(17.8, 0.8), p_home=0.30, p_away=0.10, p_noreturn=0.05)
    return dict(kind="work", arr=(8.0, 0.6), dep=(17.0, 0.6), p_always=0.08, p_absent=0.12)


def sample_fleet(rng, area, n_ev, soc0_mean, drive_kwh_day):
    """Draw one feeder fleet. Returns a dict of per-vehicle arrays. Times are clock hours."""
    F = FLEET
    cap = rng.choice(F["cap_kwh"], n_ev, p=F["cap_p"])
    rate = rng.choice(F["rate_kw"], n_ev, p=F["rate_p"])
    eta = np.clip(0.92 + F["eta_sd"] * rng.standard_normal(n_ev), 0.85, 0.97)
    soc0 = np.clip(soc0_mean + F["soc0_sd"] * rng.standard_normal(n_ev), 0.25, 0.90)
    soc0 += soc0_mean - soc0.mean()                       # keep the fleet mean equal to the aggregate
    soc0 = np.clip(soc0, 0.22, 0.90)
    P = _logistic_params(area)
    # plug-in pattern: for each vehicle an interval [t_out, t_in) during which it is away
    t_out = np.full(n_ev, np.nan); t_in = np.full(n_ev, np.nan)
    if P["kind"] == "res":
        u = rng.random(n_ev)
        commuter = u < 1 - P["p_home"] - P["p_away"]
        away_all = (u >= 1 - P["p_away"])
        # logistic transition widths s correspond to a logistic distribution of the switching time
        t_out[commuter] = P["dep"][0] + P["dep"][1] * rng.logistic(size=commuter.sum())
        t_in[commuter] = P["arr"][0] + P["arr"][1] * rng.logistic(size=commuter.sum())
        noret = commuter & (rng.random(n_ev) < P["p_noreturn"] / (1 - P["p_home"] - P["p_away"]))
        t_in[noret] = 24.0                                 # commuters that do not return the same evening
        t_out[away_all] = 0.0; t_in[away_all] = 24.0
    else:
        u = rng.random(n_ev)
        present = u < P["p_always"]
        absent = u >= 1 - P["p_absent"]
        comm = ~present & ~absent
        # workplace vehicles are plugged in between arrival and departure; "away" otherwise
        t_in[comm] = P["arr"][0] + P["arr"][1] * rng.logistic(size=comm.sum())   # arrives (plugs in)
        t_out[comm] = P["dep"][0] + P["dep"][1] * rng.logistic(size=comm.sum())  # departs
        t_in[absent] = 24.0; t_out[absent] = 0.0
    # trip energy: proportional to the hours away, mean = drive_kwh_day over the fleet
    hours_away = np.zeros(n_ev)
    for v in range(n_ev):
        hours_away[v] = away_hours(t_out[v], t_in[v], P["kind"])
    # vehicles that never plug in during the day (away all day, absent from the workplace) cannot be
    # served by the fleet and carry no trip energy here; the fleet total of drive_kwh_day per vehicle
    # is distributed over the vehicles that do plug in, which is what the aggregate store supplies
    never = np.isnan(t_out) == False
    never &= (t_out <= 0.0) & (t_in >= 24.0)
    base = hours_away / max(hours_away.mean(), 1e-9) * drive_kwh_day
    trip = base * np.exp(F["trip_cv"] * rng.standard_normal(n_ev) - 0.5 * F["trip_cv"] ** 2)
    trip[(hours_away == 0) | never] = 0.0
    # no vehicle plans a trip beyond 60 % of its usable energy; the excess is redistributed
    cap_trip = 0.6 * (0.90 - 0.20) * cap
    for _ in range(20):
        trip *= drive_kwh_day * n_ev / max(trip.sum(), 1e-9)      # exact fleet total
        over = trip > cap_trip
        if not over.any():
            break
        trip = np.minimum(trip, cap_trip)
        free = (trip > 0) & ~over
        if not free.any():
            break
        trip[free] *= 1 + (drive_kwh_day * n_ev - trip.sum()) / trip[free].sum()
    return dict(cap=cap, rate=rate, eta=eta, soc=soc0.copy(), soc0=soc0.copy(), t_out=t_out, t_in=t_in,
                trip_kwh=trip, kind=P["kind"], hours_away=hours_away, never_plugged=never)


def away_hours(t_out, t_in, kind):
    if np.isnan(t_out):
        return 0.0
    if kind == "res":
        return max(0.0, min(24.0, t_in) - max(0.0, t_out))
    # workplace: away before t_in and after t_out
    return max(0.0, min(24.0, t_in)) + max(0.0, 24.0 - t_out)


def plugged(fleet, t):
    """Boolean mask of vehicles plugged in during clock hour [t, t+1) (hour-mid test)."""
    tm = t + 0.5
    out = fleet["t_out"]; inn = fleet["t_in"]
    if fleet["kind"] == "res":
        away = (~np.isnan(out)) & (tm >= out) & (tm < inn)
    else:                                            # always-present vehicles have nan times
        away = (~np.isnan(out)) & ((tm < inn) | (tm >= out))
    return ~away


def departs_within(fleet, t):
    """Vehicles that leave during clock hour [t, t+1)."""
    out = fleet["t_out"]
    if fleet["kind"] == "res":
        return (~np.isnan(out)) & (out >= t) & (out < t + 1)
    return (~np.isnan(out)) & (out >= t) & (out < t + 1)


def returns_within(fleet, t):
    inn = fleet["t_in"]
    if fleet["kind"] == "res":
        return (~np.isnan(inn)) & (inn >= t) & (inn < t + 1)
    return (~np.isnan(inn)) & (inn >= t) & (inn < t + 1)


def allocate(p_target_kw, head_kw):
    """Proportional water-filling of p_target_kw (>= 0) over vehicles with caps head_kw (>= 0)."""
    p = np.zeros_like(head_kw)
    rem = p_target_kw
    active = head_kw > 1e-9
    for _ in range(6):
        if rem <= 1e-9 or not active.any():
            break
        share = rem * head_kw[active] / head_kw[active].sum()
        add = np.minimum(share, head_kw[active] - p[active])
        p[active] += add
        rem -= add.sum()
        active &= head_kw - p > 1e-9
    return p, rem


class VehicleLevelEnv(V2GTwoAreaEnv):
    """Closed-loop plant with individual vehicles; the controller interface is unchanged."""

    def __init__(self, cfg=None, split="train", scenario_list=None, seed=None, fleet_seed=0, allocation="departure_aware"):
        """allocation: "naive" allocates charging and discharging in proportion to the per-vehicle headroom
        and protects only the trip energy of vehicles that depart within the hour; "departure_aware" never
        discharges a vehicle below the energy of its next trip, excludes vehicles that depart within the
        hour from the upward reserve, and allocates charging first to the vehicles that still lack the
        energy of their next trip."""
        super().__init__(cfg, split, scenario_list, seed)
        self.fleet_seed = fleet_seed
        self.allocation = allocation

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed, options)
        c = self.c
        r = np.random.default_rng([self.sc["seed"], 4242, self.fleet_seed])
        self.fleets = [sample_fleet(r, i, c["n_ev"], self.sc["soc0"][i], c["drive_kwh_day"]) for i in range(2)]
        self.veh = dict(unmet_kwh=np.zeros(2), set_short_mwh=np.zeros(2), n_short_up=np.zeros(2), n_short_dn=np.zeros(2),
                        rows=[])
        self.e = np.array([np.sum(f["soc"] * f["cap"]) / 1e3 for f in self.fleets])   # MWh, fleet energy
        self.soc = self.e / self.e_cap
        return self._obs(), info

    def step(self, action):
        c, sc = self.c, self.sc
        t = self.h
        p, rho = self.decode(action)
        info = dict(hour=t, step=self.t)
        # ---- aggregate decision exactly as the aggregate plant would take it (same projection)
        d = self.dispatch(p, rho, self.e, self.t)
        p_set, r_up, r_dn = d["p_set"].copy(), d["r_up"].copy(), d["r_dn"].copy()
        nf = c["n_feeders"]
        # ---- vehicle-level allocation per feeder
        p_act = np.zeros(2); r_up_del = np.zeros(2); r_dn_del = np.zeros(2); alloc = []
        for i in range(2):
            f = self.fleets[i]
            # the participation factor scales the controllable converter rating of every vehicle,
            # as it scales the aggregate rating in the aggregate model (all vehicles share the energy)
            on = plugged(f, t)
            leaving = departs_within(f, t)
            cap_kwh, eta, soc = f["cap"], f["eta"], f["soc"]
            rate = f["rate"] * sc["participation"][i]
            # per-vehicle energy headroom for one hour (kW): discharge down to soc_min, charge up to soc_max;
            # the energy of the next trip is protected for vehicles that leave within the hour (naive) or
            # for every vehicle with a trip ahead (departure-aware)
            if self.allocation == "naive":
                need = np.where(leaving, f["trip_kwh"], 0.0)
            else:
                need = f["trip_kwh"]
            e_above = np.maximum(0.0, (soc - c["soc_min"]) * cap_kwh - need)
            h_dis = np.where(on, np.minimum(rate, e_above * eta), 0.0)
            h_ch = np.where(on, np.minimum(rate, np.maximum(0.0, (c["soc_max"] - soc) * cap_kwh) / eta), 0.0)
            if self.allocation != "naive":
                h_dis = np.where(leaving, 0.0, h_dis)
            target = p_set[i] * 1e3                                  # kW
            if target >= 0:
                pv, rem = allocate(target, h_dis); pv_ch = np.zeros_like(pv)
            elif self.allocation == "naive":
                pv_ch, rem = allocate(-target, h_ch); pv = -pv_ch
            else:
                # departure-aware charging: first the energy that vehicles still need for their next trip
                # (deficit against trip energy above the floor), then the rest in proportion to headroom
                deficit = np.where(on, np.maximum(0.0, need - np.maximum(0.0, (soc - c["soc_min"]) * cap_kwh)) / eta, 0.0)
                h1 = np.minimum(h_ch, deficit)
                pv1, rem1 = allocate(-target, h1)
                pv2, rem = allocate(rem1, h_ch - pv1) if rem1 > 1e-9 else (np.zeros_like(h_ch), 0.0)
                pv_ch = pv1 + pv2; pv = -pv_ch
            p_act[i] = (target - np.sign(target) * rem) / 1e3
            self.veh["set_short_mwh"][i] += rem / 1e3
            # deliverable reserve after the set-point allocation (power and one-hour sustained energy)
            up_head = np.where(on, np.minimum(rate - pv, np.maximum(0.0, e_above * eta - np.maximum(pv, 0.0))), 0.0)
            if self.allocation != "naive":
                up_head = np.where(leaving, 0.0, up_head)
            dn_head = np.where(on, np.minimum(rate + pv, np.maximum(0.0, (c["soc_max"] - soc) * cap_kwh / eta - np.maximum(-pv, 0.0))), 0.0)
            r_up_del[i] = up_head.sum() / 1e3; r_dn_del[i] = dn_head.sum() / 1e3
            alloc.append(dict(on=on, pv=pv, up_head=up_head, dn_head=dn_head, leaving=leaving))
        r_up_eff = np.minimum(r_up, r_up_del); r_dn_eff = np.minimum(r_dn, r_dn_del)
        self.veh["n_short_up"] += (r_up_del < r_up - 1e-6); self.veh["n_short_dn"] += (r_dn_del < r_dn - 1e-6)
        # ---- slow layer with the delivered power
        vio = np.zeros(2); vmin = np.zeros(2); vmax = np.zeros(2); loss = np.zeros(2); under = np.zeros(2); over = np.zeros(2)
        for i in range(2):
            vm, ls = self.feeder.solve(*self._injections(i, t, p_act[i]))
            v = vm[1:]
            under[i] = np.sum(np.maximum(0, c["v_lo"] - v)); over[i] = np.sum(np.maximum(0, v - c["v_hi"]))
            vio[i] = under[i] + c["w_ov"] * over[i]; vmin[i], vmax[i], loss[i] = v.min(), v.max(), ls
        # ---- fast layer with the deliverable reserve
        H = self._inertia(t)
        sim = self.lfc.run(H, r_up_eff * nf, self._disturbance(t), r_dn_eff * nf)
        fm = TwoAreaLFC.metrics(sim, self.lfc.dt)
        pev_f = sim["pev_mw"] / nf
        e_out_w, e_in_w = self.regulation_energy(pev_f, self.lfc.dt)
        sim_ou = self.lfc.run(H, r_up_eff * nf, self._disturbance(t, with_step=False), r_dn_eff * nf)
        e_out_ou, e_in_ou = self.regulation_energy(sim_ou["pev_mw"] / nf, self.lfc.dt)
        n_rest = 3600.0 / (self.lfc.n * self.lfc.dt) - 1.0
        e_out, e_in = e_out_w + n_rest * e_out_ou, e_in_w + n_rest * e_in_ou
        # ---- vehicle energy update: set-point, regulation energy (allocated like the reserve), trips
        unmet = np.zeros(2)
        for i in range(2):
            f = self.fleets[i]; a = alloc[i]
            cap_kwh, eta = f["cap"], f["eta"]
            pv = a["pv"]
            de = np.where(pv >= 0, -pv / eta, -pv * eta)                      # kWh over the hour
            w_up = a["up_head"] / max(a["up_head"].sum(), 1e-9); w_dn = a["dn_head"] / max(a["dn_head"].sum(), 1e-9)
            de += -e_out[i] * 1e3 * w_up / eta + e_in[i] * 1e3 * w_dn * eta
            f["soc"] = f["soc"] + de / cap_kwh
            # departures: a vehicle needs its trip energy above soc_min when it leaves
            lv = a["leaving"]
            avail_kwh = np.maximum(0.0, (f["soc"] - c["soc_min"]) * cap_kwh)
            short = np.where(lv, np.maximum(0.0, f["trip_kwh"] - avail_kwh), 0.0)
            unmet[i] = short.sum() / 1e3
            self.veh["unmet_kwh"][i] += short.sum()
            # returns: trip energy is withdrawn when the vehicle comes back (bounded by what it had)
            rt = returns_within(f, t)
            use = np.where(rt, np.minimum(f["trip_kwh"], np.maximum(0.0, (f["soc"] - c["soc_min"]) * cap_kwh)), 0.0)
            f["soc"] = np.clip(f["soc"] - use / cap_kwh, c["soc_min"], c["soc_max"])
        e_before = self.e.copy()
        self.e = np.array([np.sum(f["soc"] * f["cap"]) / 1e3 for f in self.fleets])
        self.soc = self.e / self.e_cap
        thr = (np.abs(p_act) + e_out + e_in) / self.e_cap * 100.0
        cost_v = c["w_v"] * vio.sum()
        cost_f = c["w_f"] * np.sum(fm["nadir_hz"] / 0.1) + c["w_tie"] * fm["tie_rms_mw"] / 10.0
        cost_d = c["w_deg"] * thr.sum()
        cost_u = c["w_unmet"] * unmet.sum() / self.e_cap
        self.t += 1
        done = self.t >= 24
        self.h = (self.t + c["start_hour"]) % 24
        cost_t = c["w_term"] * np.sum(np.maximum(0.0, self.e_target / self.e_cap - self.soc)) * 100 if done else 0.0
        cost = cost_v + cost_f + cost_d + cost_u + cost_t
        socs = np.concatenate([f["soc"] for f in self.fleets])
        info.update(p_set_mw=p_set, p_act_mw=p_act, rho=rho, reserve_mw_area=0.5 * (r_up + r_dn) * nf,
                    reserve_up_mw_area=r_up * nf, reserve_dn_mw_area=r_dn * nf,
                    reserve_up_del_mw_area=r_up_del * nf, reserve_dn_del_mw_area=r_dn_del * nf,
                    reserve_up_eff_mw_area=r_up_eff * nf, reserve_dn_eff_mw_area=r_dn_eff * nf,
                    clip=d["proj"], raw_clip=self._raw_clip.copy(), proj=d["proj"], proj_term=d["proj_term"],
                    vmin=vmin, vmax=vmax, under=under, over=over, loss_mw=loss, soc=self.soc.copy(),
                    soc_p10=np.array([np.percentile(f["soc"], 10) for f in self.fleets]),
                    soc_sd=np.array([f["soc"].std() for f in self.fleets]),
                    n_plugged=np.array([int(a["on"].sum()) for a in alloc]),
                    nadir_hz=fm["nadir_hz"], rms_hz=fm["rms_hz"], rocof=fm["rocof_hz_s"],
                    tie_rms_mw=fm["tie_rms_mw"], tie_max_mw=fm["tie_max_mw"], ace_rms=fm["ace_rms"],
                    unmet_mwh=unmet, p_rate_mw=d["p_rate"], e_before_mwh=e_before, e_after_mwh=self.e.copy(),
                    reg_gross_mwh_dec=(e_out + e_in) * nf, reg_batt_mwh=(-e_out / c["eta_dis"] + c["eta_ch"] * e_in) * nf,
                    cost=dict(v=cost_v, f=cost_f, d=cost_d, u=cost_u, t=cost_t))
        return self._obs(), -c["reward_scale"] * cost, done, False, info
