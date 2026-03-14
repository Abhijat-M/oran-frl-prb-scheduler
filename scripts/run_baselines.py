import argparse
import numpy as np
import pandas as pd
from tqdm import trange

from src.utils.io import load_yaml, ensure_dir
from src.utils.seed import set_seed
from src.envs.multicell_prb_env import MultiCellPRBEnv
from src.envs.channel_models import sinr_to_cqi, spectral_efficiency_from_cqi

from src.baselines.random_policy import random_schedule
from src.baselines.round_robin import RoundRobinScheduler
from src.baselines.max_cqi import max_cqi_schedule
from src.baselines.proportional_fair import ProportionalFairScheduler


def run_policy(env, policy_name: str, steps: int = 2000):
    obs, _ = env.reset()

    rr = RoundRobinScheduler(env.n_users, env.k)
    pf = ProportionalFairScheduler(env.n_users, env.k)

    rows = []
    for t in trange(steps, desc=f"[{policy_name}] cell={env.cell_id}"):
        if policy_name == "random":
            action = random_schedule(env.n_users, env.k)

        elif policy_name == "round_robin":
            action = rr.act()

        elif policy_name == "max_cqi":
            cqi = sinr_to_cqi(env.sinr_db)
            action = max_cqi_schedule(cqi, env.k)

        elif policy_name == "proportional_fair":
            cqi = sinr_to_cqi(env.sinr_db)
            inst_rate = spectral_efficiency_from_cqi(cqi).astype(np.float32)
            action = pf.act(inst_rate)

        else:
            raise ValueError(f"Unknown baseline: {policy_name}")

        obs, reward, term, trunc, info = env.step(action)

        if policy_name == "proportional_fair":
            pf.update(env.last_thr)

        rows.append({
            "t": t,
            "reward": reward,
            "sum_thr": info["sum_thr"],
            "avg_queue": info["avg_queue"],
            "fairness": info["fairness"],
            "dup_count": info["dup_count"],
        })

        if trunc:
            obs, _ = env.reset()

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/env.yaml")
    ap.add_argument("--steps", type=int, default=5000)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])

    ensure_dir("data/results/baselines")

    baselines = ["random", "round_robin", "max_cqi", "proportional_fair"]

    for cell_id in range(cfg["env"]["n_cells"]):
        env = MultiCellPRBEnv(cfg, cell_id=cell_id)

        for b in baselines:
            df = run_policy(env, b, steps=args.steps)
            out_path = f"data/results/baselines/{b}_cell{cell_id}.csv"
            df.to_csv(out_path, index=False)
            print(f"[OK] Saved: {out_path}")


if __name__ == "__main__":
    main()
