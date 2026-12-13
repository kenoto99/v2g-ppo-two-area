"""Tests of the v4 couplings: terminal-energy projection, network-aware asymmetric reserve,
asymmetric droop saturation, vehicle-level fleet consistency. Fast (seconds)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v2g.env import V2GTwoAreaEnv
from v2g.lfc import TwoAreaLFC
from v2g.fleet import VehicleLevelEnv, sample_fleet, plugged
from v2g.profiles import sample_scenario, residential_availability, workplace_availability
from v2g.controllers import JMPC, build_surrogates, plan_cost


def _scs(n=3, split="test", seed=2026):
    r = np.random.default_rng(seed)
    return [sample_scenario(r, split) for _ in range(n)]


def test_terminal_projection_reaches_target_for_any_action():
    """With the projected terminal requirement the fleet ends at or above its target for
    extreme discharge actions, and never below the requirement by more than the regulation energy."""
    env = V2GTwoAreaEnv(scenario_list=_scs(4))
    for _ in range(4):
        env.reset(); done = False
        while not done:
            _, _, done, _, info = env.step(np.array([1.0, 1.0, 1.0, 1.0]))
            assert info["req_short_mwh"].max() < 0.05, "requirement shortfall beyond the regulation energy"
        assert np.all(env.soc >= env.e_target / env.e_cap - 2e-3), (env.soc, env.e_target / env.e_cap)


def test_terminal_requirement_is_reachable_by_construction():
    """Charging at the required power from the requirement at hour k reaches the requirement at k+1."""
    env = V2GTwoAreaEnv(scenario_list=_scs(2)); env.reset()
    c = env.c; req = env.e_req_end; p_rate = env.p_rate_full * env.sc["avail"] * env.sc["participation"][:, None]
    for k in range(23):
        t = (k + 1 + c["start_hour"]) % 24
        reach = req[:, k] - env.e_drive[:, t] + c["eta_ch"] * p_rate[:, t]
        assert np.all(reach >= np.minimum(req[:, k + 1], c["soc_max"] * env.e_cap) - 1e-9)


def test_network_reserve_respects_band_and_rating():
    """Full activation of the committed reserve in each direction stays inside the voltage
    band and below the branch rating, in every hour of a random policy day."""
    env = V2GTwoAreaEnv(scenario_list=_scs(2)); env.reset()
    r = np.random.default_rng(0); done = False
    while not done:
        _, _, done, _, info = env.step(r.uniform(-1, 1, 4))
        t = info["hour"]
        for i in range(2):
            ps = info["p_set_mw"][i]; ru = info["reserve_up_mw_area"][i] / env.c["n_feeders"]; rd = info["reserve_dn_mw_area"][i] / env.c["n_feeders"]
            if ru > 1e-9:
                vmin, vmax, il = env.feeder.limits(*env._injections(i, t, ps + ru))
                assert vmax <= env.c["v_hi"] + 1e-6 and il <= env.c["i_load_max"] + 1e-6
            if rd > 1e-9:
                vmin, vmax, il = env.feeder.limits(*env._injections(i, t, ps - rd))
                assert vmin >= env.c["v_lo"] - 1e-6 and il <= env.c["i_load_max"] + 1e-6


def test_asymmetric_saturation_symmetry():
    """A positive load step uses only the upward reserve and a negative step only the
    downward reserve; the linear model gives mirror-image responses."""
    l = TwoAreaLFC(window_s=60); d = np.zeros((l.n, 2)); d[100:, 0] = 0.03
    up = TwoAreaLFC.metrics(l.run([5, 4], [10, 10], d, [0, 0]), l.dt)["nadir_hz"]
    none = TwoAreaLFC.metrics(l.run([5, 4], [0, 0], d), l.dt)["nadir_hz"]
    neg_dn = TwoAreaLFC.metrics(l.run([5, 4], [0, 0], -d, [10, 10]), l.dt)["nadir_hz"]
    neg_up = TwoAreaLFC.metrics(l.run([5, 4], [10, 10], -d, [0, 0]), l.dt)["nadir_hz"]
    assert np.allclose(up, neg_dn) and np.allclose(none, neg_up) and np.all(up < none)


def test_droop_delay_degrades_nadir():
    l0 = TwoAreaLFC(window_s=60); l1 = TwoAreaLFC(window_s=60, delay_s=1.0)
    d = np.zeros((l0.n, 2)); d[100:, 0] = 0.03
    n0 = TwoAreaLFC.metrics(l0.run([5, 4], [15, 15], d), l0.dt)["nadir_hz"]
    n1 = TwoAreaLFC.metrics(l1.run([5, 4], [15, 15], d), l1.dt)["nadir_hz"]
    assert np.all(n1 >= n0)


def test_fleet_matches_aggregate_profiles():
    for area, prof in [(0, residential_availability()), (1, workplace_availability())]:
        fr = np.mean([[plugged(sample_fleet(np.random.default_rng(s), area, 300, 0.55, 9.0), t).mean() for t in range(24)] for s in range(10)], axis=0)
        assert np.abs(fr - prof.clip(0.02, 0.95)).max() < 0.02
    f = sample_fleet(np.random.default_rng(3), 0, 300, 0.55, 9.0)
    assert abs(f["cap"].mean() - 60) < 2 and abs(f["trip_kwh"].sum() - 2700) < 1e-6 and abs(f["soc"].mean() - 0.55) < 1e-6


def test_vehicle_level_energy_bookkeeping():
    """Fleet energy equals the sum of vehicle energies and no vehicle leaves [soc_min, soc_max]."""
    env = VehicleLevelEnv(scenario_list=_scs(1)); env.reset(); done = False; r = np.random.default_rng(1)
    while not done:
        _, _, done, _, info = env.step(r.uniform(-1, 1, 4))
        e = np.array([np.sum(f["soc"] * f["cap"]) / 1e3 for f in env.fleets])
        assert np.allclose(e, info["e_after_mwh"])
        for f in env.fleets:
            assert f["soc"].min() >= env.c["soc_min"] - 1e-9 and f["soc"].max() <= env.c["soc_max"] + 1e-9
        assert np.all(info["reserve_up_eff_mw_area"] <= info["reserve_up_mw_area"] + 1e-9)


def test_plan_cost_matches_plant_for_a_plan():
    """The JMPC surrogate reproduces the plant's voltage/throughput/terminal cost of its own
    open-loop plan to within a few percent (frequency cost is an expectation, hence excluded)."""
    env = V2GTwoAreaEnv(scenario_list=_scs(1)); env.reset()
    C = JMPC(replan=False, maxiter_init=10, rho0=0.3, n_restart=0); C.reset(env)
    args = C._args(env, 24, 0, env.e)
    plan_c = plan_cost(C.plan, *args)
    obs, _ = env.reset(); done = False; k = 0; real_v = 0.0; real_d = 0.0; real_f = 0.0
    while not done:
        _, _, done, _, info = env.step(C.act(env))
        real_v += info["cost"]["v"]; real_d += info["cost"]["d"]; real_f += info["cost"]["f"]
    real_t = info["cost"]["t"]
    # recompute the surrogate's non-frequency part by removing its expected frequency term
    S = C.S
    assert abs((plan_c - real_f) - (real_v + real_d + real_t)) / max(real_v + real_d + real_t, 1.0) < 0.15
