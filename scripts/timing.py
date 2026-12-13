"""Online computation time of the controllers on one CPU core (five test days).
Usage: python scripts/timing.py   (writes results/eval/timing.json)"""
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
torch.set_num_threads(1)
from v2g.env import V2GTwoAreaEnv
from v2g.controllers import JMPC, DayAheadOpt
from v2g.profiles import sample_scenario

rt = np.random.default_rng(2026); SCS = [sample_scenario(rt, "test") for _ in range(5)]
out = {}
for name, C in [("JMPC", JMPC()), ("JDAO", JMPC(replan=False)), ("DAO", DayAheadOpt(maxiter=20))]:
    env = V2GTwoAreaEnv(scenario_list=SCS); T = []; Tplan = []; Tstep = []
    for k in range(5):
        env.reset(); t0 = time.time(); C.reset(env); Tplan.append(time.time() - t0); done = False; ts = []
        while not done:
            t1 = time.time(); a = C.act(env); ts.append(time.time() - t1); _, _, done, _, _ = env.step(a)
        T.append(time.time() - t0); Tstep.append(np.mean(ts))
    out[name] = dict(day_s=float(np.mean(T)), plan_s=float(np.mean(Tplan)), act_s=float(np.mean(Tstep)))
from stable_baselines3 import PPO
m = PPO.load(sorted(glob.glob("results/ppo_main_s*"))[0] + "/best_model.zip", device="cpu")
env = V2GTwoAreaEnv(scenario_list=SCS); ts = []
for k in range(5):
    o, _ = env.reset(); done = False
    while not done:
        t1 = time.time()
        with torch.no_grad():
            ot, _ = m.policy.obs_to_tensor(o); a = m.policy.get_distribution(ot).distribution.mean.cpu().numpy()[0]
        ts.append(time.time() - t1); o, _, done, _, _ = env.step(a)
out["PPO"] = dict(act_s=float(np.mean(ts)), day_s=float(np.sum(ts[:24])))
json.dump(out, open("results/eval/timing.json", "w"), indent=1); print(out)
