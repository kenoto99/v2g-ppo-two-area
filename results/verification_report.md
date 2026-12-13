# Verification report

Generated 2026-12-14 04:16 by `scripts/verify_all.py` (model v4).

**Summary: 114 PASS, 0 FAIL.**


## 1. Physics and bookkeeping tests (tests/)

| Result | Check | Detail |
|---|---|---|
| PASS | test_bfs_vs_pandapower | cases=50, max_v_err_pu=1.829e-10, max_loss_err_kw=1.758e-07, base_vmin_pu=0.9131, base_vmin_bus=18, base_loss_kw=202.7 |
| PASS | test_lfc_steady_state | df_sim_hz=-0.02381, df_theory_hz=-0.02381, tie_sim_mw=-5, tie_theory_mw=-5, agc_df_end_hz=-5.851e-09, agc_tie_end_mw=-1.147e-06 |
| PASS | test_regulation_energy_integral | e_out_mwh=0.01667, e_in_mwh=0.008333, batt_mwh=-0.01045, expected_batt_mwh=-0.01045 |
| PASS | test_feasibility_random_policy | steps=960, max_power_excess_mw=0, max_reserve_excess_mw=0, min_sustained_margin_mwh=0, max_energy_violation_mwh=0, soc_min=0.2, soc_max=0.8335, max_energy_closure_err_mwh=1.776e-15, raw_clip_components=1576, projection_events=16 |
| PASS | test_feasibility_fullhour | steps=144, max_power_excess_mw=0, max_reserve_excess_mw=0, min_sustained_margin_mwh=0, max_energy_violation_mwh=0, soc_min=0.2, soc_max=0.9, max_energy_closure_err_mwh=3.553e-15, raw_clip_components=221, projection_events=8 |
| PASS | test_no_reserve_from_mobility_shortfall | cases=600, max_energy_violation_mwh=0, cases_with_reserve=535 |
| PASS | test_clip_counters_distinct | case1_raw=[False, False, False, False], case1_proj=[True, True], case2_raw=[True, False, True, False] |
| PASS | test_terminal_projection_reaches_target_for_any_action |  |
| PASS | test_terminal_requirement_is_reachable_by_construction |  |
| PASS | test_network_reserve_respects_band_and_rating |  |
| PASS | test_asymmetric_saturation_symmetry |  |
| PASS | test_droop_delay_degrades_nadir |  |
| PASS | test_fleet_matches_aggregate_profiles |  |
| PASS | test_vehicle_level_energy_bookkeeping |  |
| PASS | test_plan_cost_matches_plant_for_a_plan |  |

## 2. IEEE 33-bus verification against pandapower (scripts/validate_models.py re-run)

| Result | Check | Detail |
|---|---|---|
| PASS | validate_models.py runs | return code 0 |
| PASS | max |V_BFS - V_pandapower| < 1e-8 p.u. | 1.220e-10 p.u. |
| PASS | max loss difference < 1e-5 kW | 5.240e-08 kW |
| PASS | base case Vmin = 0.9131 p.u. at bus 18 | 0.91309 p.u. |
| PASS | base case loss = 202.68 kW | 202.677 kW |
| PASS | LFC steady-state df = -0.0238095 Hz | sim -0.0238095238 Hz |
| PASS | LFC steady-state dPtie = -5 MW | sim -5.000000000 MW |

## 3. Provenance: every result comes from model v4

| Result | Check | Detail |
|---|---|---|
| PASS | energy balance closes in every evaluated hour (max |error| < 1e-9 MWh) | max 3.6e-15 MWh over 2940 controller-days in 49 files |
| PASS | scheduled plus droop power never exceeds charger or energy limits (< 1e-9 MW, round-off) | max 6.939e-17 MW |
| PASS | droop power never exceeds the committed reserve in either direction |  |
| PASS | no SoC-limit violation caused by regulation |  |
| PASS | sustained-activation margin never negative | min 0.000e+00 MWh |
| PASS | terminal requirement met in every hour up to the regulation energy (< 0.05 MWh) | max shortfall 3.553e-15 MWh |
| PASS | no branch above its rating at any schedule | max loading 0.653 |
| PASS | environment ENV_VERSION = v4, terminal_mode projected, reserve_network on, deg_regulation on |  |
| PASS | all evaluation files newer than the final model code | none stale |
| PASS | ppo_gsdeonly_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_gsdeonly_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_gsdeonly_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_main_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 33 min |
| PASS | ppo_main_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 33 min |
| PASS | ppo_main_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 20 min |
| PASS | ppo_main_s3 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 20 min |
| PASS | ppo_main_s4 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 19 min |
| PASS | ppo_noDeg_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 40 min |
| PASS | ppo_noDeg_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_noDeg_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_noDeg_s3 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 20 min |
| PASS | ppo_noDeg_s4 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 19 min |
| PASS | ppo_noF_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 30 min |
| PASS | ppo_noF_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 30 min |
| PASS | ppo_noF_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 37 min |
| PASS | ppo_noF_s3 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 36 min |
| PASS | ppo_noF_s4 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 40 min |
| PASS | ppo_noOV_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 19 min |
| PASS | ppo_noOV_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 20 min |
| PASS | ppo_noOV_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_noOV_s3 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_noOV_s4 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_nodelta_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_nodelta_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_nodelta_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_squash_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_squash_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_squash_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_squashonly_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_squashonly_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_squashonly_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_wF2_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_wF2_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_wF2_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_wF8_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 24 min |
| PASS | ppo_wF8_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 24 min |
| PASS | ppo_wF8_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_wV100_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_wV100_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 23 min |
| PASS | ppo_wV100_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 22 min |
| PASS | ppo_wV25_s0 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 24 min |
| PASS | ppo_wV25_s1 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 25 min |
| PASS | ppo_wV25_s2 trained in environment v4 with 400k steps | env_version=v4, steps=400000, wall 25 min |
| PASS | five main seeds 0-4 present | seeds [0, 1, 2, 3, 4] |
| PASS | full activation of the committed reserve keeps the feeder inside the band and rating (representative-day traces) | 0 violations in 397 activations |

## 4. Manuscript numbers recomputed independently from raw results

| Result | Check | Detail |
|---|---|---|
| PASS | consecutive-day evaluation: macros recomputed and day 1 reproduces the independent evaluation | consistent |
| PASS | vehicle-level validation: macros recomputed and aggregate rerun reproduces Table test | consistent |
| PASS | robustness study: macros recomputed and nominal case reproduces Table test | 16 cases |
| PASS | droop stability scan: boundary points re-simulated and the 25/tau gain cap is stable | consistent |
| PASS | degradation account: macros recomputed and day 1 reproduced from the hourly record | consistent |
| PASS | all recomputed macros equal the manuscript values | 935 macros checked |
| PASS | FinalValCost | 144.8 |
| PASS | PlateauStepK | 230 (recomputed 230) |
| PASS | every macro-like command used in the text is a defined result macro or a LaTeX command | 256 candidates scanned (compile check below is authoritative) |

## 5. Generated artefacts identical between code and manuscript folders

| Result | Check | Detail |
|---|---|---|
| PASS | table_ablation.tex in manuscript identical to generated file |  |
| PASS | table_activation.tex in manuscript identical to generated file |  |
| PASS | table_chained.tex in manuscript identical to generated file |  |
| PASS | table_clip.tex in manuscript identical to generated file |  |
| PASS | table_daorho.tex in manuscript identical to generated file |  |
| PASS | table_degradation.tex in manuscript identical to generated file |  |
| PASS | table_droop.tex in manuscript identical to generated file |  |
| PASS | table_modes.tex in manuscript identical to generated file |  |
| PASS | table_regenergy.tex in manuscript identical to generated file |  |
| PASS | table_robust.tex in manuscript identical to generated file |  |
| PASS | table_s_runs.tex in manuscript identical to generated file |  |
| PASS | table_sensitivity.tex in manuscript identical to generated file |  |
| PASS | table_stress.tex in manuscript identical to generated file |  |
| PASS | table_surrogate.tex in manuscript identical to generated file |  |
| PASS | table_test.tex in manuscript identical to generated file |  |
| PASS | table_variants.tex in manuscript identical to generated file |  |
| PASS | table_vehicle.tex in manuscript identical to generated file |  |
| PASS | results_macros.tex identical to generated macros.tex |  |
| PASS | fig_box.pdf regenerated after the final evaluation and copied |  |
| PASS | fig_day.pdf regenerated after the final evaluation and copied |  |
| PASS | fig_feeder.pdf regenerated after the final evaluation and copied |  |
| PASS | fig_freq.pdf regenerated after the final evaluation and copied |  |
| PASS | fig_heatmap.pdf regenerated after the final evaluation and copied |  |
| PASS | fig_learning.pdf regenerated after the final evaluation and copied |  |
| PASS | fig_policy.pdf regenerated after the final evaluation and copied |  |
| PASS | fig_profiles.pdf regenerated after the final evaluation and copied |  |

## 6. Manuscript text: literal numbers outside macros

| Result | Check | Detail |
|---|---|---|
| PASS | no result-like literal numbers outside the whitelist of model parameters | non-whitelisted literals: none |
| PASS | manuscript compiles without undefined control sequences or references |  |
