"""PPO (rsl_rl) on the batched touch-the-tabletop task, plus a throughput benchmark.

  python scripts/train_touch.py --bench 256,1024,4096,8192   # physics-only env steps/s
  python scripts/train_touch.py --num_envs 4096 --iters 300   # PPO
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warp as wp  # noqa: E402

wp.config.quiet = True
from g1_utter.env_touch import TouchTopEnv  # noqa: E402

TRAIN_CFG = {
    "num_steps_per_env": 24,
    "save_interval": 100,
    "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
    "policy": {"class_name": "ActorCritic", "init_noise_std": 0.5, "actor_obs_normalization": True,
               "critic_obs_normalization": True, "actor_hidden_dims": [256, 256, 128],
               "critic_hidden_dims": [256, 256, 128], "activation": "elu"},
    "algorithm": {"class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-3,
                  "schedule": "adaptive", "desired_kl": 0.01, "gamma": 0.99, "lam": 0.95, "entropy_coef": 0.005,
                  "clip_param": 0.2, "value_loss_coef": 1.0, "max_grad_norm": 1.0},
}


def bench(sizes, device, steps=100, coupling="helical"):
    out = []
    for n in sizes:
        t0 = time.time()
        env = TouchTopEnv(num_envs=n, device=device, coupling=coupling)
        init = time.time() - t0
        a = torch.zeros(n, env.num_actions, device=device)
        for _ in range(10):
            env.step(a)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(steps):
            a.uniform_(-1, 1)
            env.step(a)
        torch.cuda.synchronize()
        dt = time.time() - t
        nacon = int(wp.to_torch(env.d.nacon)[0])
        r = {"coupling": coupling, "num_envs": n, "init_s": round(init, 1), "env_steps_per_s": round(n * steps / dt),
             "physics_steps_per_s": round(n * steps * 5 / dt), "realtime_x": round(n * steps * 0.02 / dt),
             "contacts_per_world": round(nacon / n, 1)}
        print(json.dumps(r), flush=True)
        out.append(r)
        del env
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--bench", default="")
    ap.add_argument("--log_dir", default=os.environ.get("LOG_DIR", "runs/touch"))
    ap.add_argument("--coupling", default="helical", choices=["helical", "convex", "simple"])
    a = ap.parse_args()
    if a.bench:
        res = bench([int(x) for x in a.bench.split(",")], a.device, coupling=a.coupling)
        os.makedirs(a.log_dir, exist_ok=True)
        json.dump(res, open(os.path.join(a.log_dir, "bench.json"), "w"), indent=1)
        return
    from rsl_rl.runners import OnPolicyRunner
    env = TouchTopEnv(num_envs=a.num_envs, device=a.device, coupling=a.coupling)
    runner = OnPolicyRunner(env, json.loads(json.dumps(TRAIN_CFG)), log_dir=a.log_dir, device=a.device)
    t = time.time()
    runner.learn(a.iters, init_at_random_ep_len=True)
    dt = time.time() - t
    n = a.iters * TRAIN_CFG["num_steps_per_env"] * a.num_envs
    print(json.dumps({"iters": a.iters, "wall_s": round(dt, 1), "env_steps": n, "steps_per_s_incl_ppo": round(n / dt)}))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
