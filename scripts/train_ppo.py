"""Train PPO (Stable-Baselines3) on the two-time-scale V2G environment.
Usage: python scripts/train_ppo.py --seed 0 --steps 200000 --tag main [--cfg '{"w_f":0}']"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from v2g.env import V2GTwoAreaEnv, ENV_VERSION
from v2g.profiles import sample_scenario

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=200000)
ap.add_argument("--tag", default="main")
ap.add_argument("--cfg", default="{}")
ap.add_argument("--squash", action="store_true", help="tanh-squashed Gaussian policy with gSDE (bounded actions)")
ap.add_argument("--squash-only", action="store_true", help="tanh-squashed Gaussian policy with ordinary Gaussian exploration")
ap.add_argument("--gsde-only", action="store_true", help="clipped Gaussian policy with gSDE exploration (no squashing)")
ap.add_argument("--n-envs", type=int, default=4)
args = ap.parse_args()
cfg = json.loads(args.cfg)
torch.set_num_threads(1)
out = f"results/ppo_{args.tag}_s{args.seed}"
os.makedirs(out, exist_ok=True)

val_rng = np.random.default_rng(10_000)          # fixed validation days (not used for training)
val_sc = [sample_scenario(val_rng, "val") for _ in range(10)]


def make(i):
    return lambda: Monitor(V2GTwoAreaEnv(cfg=cfg, split="train", seed=1000 * args.seed + i))


class EvalCB(BaseCallback):
    def __init__(self, every=6144, log=None, best=-np.inf, next_eval=0):
        super().__init__(); self.every = every; self.log = log or []; self.next = next_eval
        self.best = best

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            env = V2GTwoAreaEnv(cfg=cfg, scenario_list=val_sc)
            R = []
            for _ in range(len(val_sc)):
                o, _ = env.reset(); done = False; tot = 0.0
                while not done:
                    a, _ = self.model.predict(o, deterministic=True)
                    if args.squash_only:
                        a = np.tanh(a)
                    o, r, done, _, _ = env.step(a); tot += r
                R.append(tot)
            ep = [e["r"] for e in self.model.ep_info_buffer]
            self.log.append(dict(step=self.num_timesteps, val_mean=float(np.mean(R)), val_std=float(np.std(R)),
                                 train_mean=float(np.mean(ep)) if ep else None, time=time.time() - t0))
            if np.mean(R) > self.best:
                self.best = np.mean(R); self.model.save(f"{out}/best_model")
            json.dump(self.log, open(f"{out}/learning_curve.json", "w"))
            # checkpoint for resumption after an interrupted run (model, curve, best score, next eval step)
            self.model.save(f"{out}/checkpoint_model")
            json.dump(dict(step=self.num_timesteps, best=float(self.best), next=self.next, resumed=RESUMED),
                      open(f"{out}/checkpoint.json", "w"))
        return True


pk = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), activation_fn=torch.nn.Tanh, log_std_init=-0.5)
extra = {}
if args.squash:
    # bounded-action alternative: tanh-squashed output with generalised state-dependent exploration
    pk.update(squash_output=True)
    extra = dict(use_sde=True, sde_sample_freq=4)
elif args.squash_only:
    # SB3 only squashes with gSDE; emulate a squashed Gaussian with independent noise by a tanh
    # action wrapper around the environment (actions are tanh(raw) before they reach the plant)
    import gymnasium as gym

    class TanhAction(gym.ActionWrapper):
        def action(self, a):
            return np.tanh(a)

    def make(i, _make=make):
        return lambda: Monitor(TanhAction(V2GTwoAreaEnv(cfg=cfg, split="train", seed=1000 * args.seed + i)))
elif args.gsde_only:
    extra = dict(use_sde=True, sde_sample_freq=4)
venv = DummyVecEnv([make(i) for i in range(args.n_envs)])   # after the variant block so the tanh wrapper applies
venv.seed(args.seed)
RESUMED = []
ck = f"{out}/checkpoint.json"
if os.path.exists(ck) and os.path.exists(f"{out}/checkpoint_model.zip") and not os.path.exists(f"{out}/meta.json"):
    # resume an interrupted run from its last checkpoint; the resumption is recorded in meta.json
    c = json.load(open(ck))
    RESUMED = list(c.get("resumed", [])) + [int(c["step"])]
    model = PPO.load(f"{out}/checkpoint_model", env=venv, device="cpu")
    cb = EvalCB(log=json.load(open(f"{out}/learning_curve.json")), best=c["best"], next_eval=c["next"])
    t0 = time.time() - (cb.log[-1]["time"] if cb.log else 0.0)
    # the remaining budget only, and the linear decay continued from where it stopped:
    # SB3 measures progress against the steps of this learn() call, so the schedule is rescaled
    remaining = max(args.steps - int(model.num_timesteps), 0)
    frac = remaining / args.steps
    model.learning_rate = lambda f, frac=frac: 3e-4 * f * frac
    model._setup_lr_schedule()
    print("resuming", args.tag, args.seed, "from step", c["step"], "remaining", remaining, flush=True)
    if remaining > 0:
        model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=False)
else:
    model = PPO("MlpPolicy", venv, seed=args.seed, learning_rate=lambda f: 3e-4 * f,  # linear decay to 0
                n_steps=384, batch_size=256,
                n_epochs=10, gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5,
                max_grad_norm=0.5, policy_kwargs=pk, verbose=0, **extra)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=EvalCB())
model.save(f"{out}/final_model")
json.dump(dict(args=vars(args), cfg=cfg, env_version=ENV_VERSION, wall_s=time.time() - t0, resumed_from_steps=RESUMED,
               hyper=dict(lr="3e-4 linear decay to 0", n_steps=384, n_envs=args.n_envs, batch=256, epochs=10, gamma=0.995,
                          gae=0.95, clip=0.2, net="128-128 tanh", log_std_init=-0.5)),
          open(f"{out}/meta.json", "w"), indent=2)
print("done", args.tag, args.seed, time.time() - t0)
