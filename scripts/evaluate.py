import argparse
import pandas as pd
from tqdm import trange

from stable_baselines3 import PPO

from src.utils.io import load_yaml, ensure_dir
from src.utils.seed import set_seed
from src.envs.multicell_prb_env import MultiCellPRBEnv


def eval_ppo(model_path: str, cfg_env: dict, cell_id: int, steps: int = 5000):
    env = MultiCellPRBEnv(cfg_env, cell_id=cell_id)
    model = PPO.load(model_path)

    obs, _ = env.reset()
    rows = []

    for t in trange(steps, desc=f"[PPO eval] cell={cell_id}"):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(action)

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


def summarize(df: pd.DataFrame, name: str):
    return {
        "name": name,
        "reward_mean": float(df["reward"].mean()),
        "sum_thr_mean": float(df["sum_thr"].mean()),
        "avg_queue_mean": float(df["avg_queue"].mean()),
        "fairness_mean": float(df["fairness"].mean()),
        "dup_mean": float(df["dup_count"].mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--local_model", type=str, default="data/results/models/local_ppo_cell0.zip")
    ap.add_argument("--fed_model", type=str, default="data/results/models/fed_global.zip")
    args = ap.parse_args()

    cfg_env = load_yaml("configs/env.yaml")
    set_seed(cfg_env["seed"])

    ensure_dir("data/results/eval")

    summary_rows = []

    for cell_id in range(cfg_env["env"]["n_cells"]):
        local_df = eval_ppo(args.local_model, cfg_env, cell_id, steps=args.steps)
        fed_df = eval_ppo(args.fed_model, cfg_env, cell_id, steps=args.steps)

        local_path = f"data/results/eval/local_ppo_cell{cell_id}.csv"
        fed_path = f"data/results/eval/fed_ppo_cell{cell_id}.csv"
        local_df.to_csv(local_path, index=False)
        fed_df.to_csv(fed_path, index=False)

        summary_rows.append(summarize(local_df, f"local_ppo_cell{cell_id}"))
        summary_rows.append(summarize(fed_df, f"fed_ppo_cell{cell_id}"))

        print(f"[OK] Saved eval CSVs for cell {cell_id}")

    # Baselines summary (if exist)
    baselines = ["random", "round_robin", "max_cqi", "proportional_fair"]
    for cell_id in range(cfg_env["env"]["n_cells"]):
        for b in baselines:
            path = f"data/results/baselines/{b}_cell{cell_id}.csv"
            try:
                df = pd.read_csv(path)
                summary_rows.append(summarize(df, f"{b}_cell{cell_id}"))
            except FileNotFoundError:
                print(f"[WARN] Missing baseline file: {path}")

    summary_df = pd.DataFrame(summary_rows)
    out = "data/results/eval/summary.csv"
    summary_df.to_csv(out, index=False)

    print(f"\n[OK] Summary saved to: {out}")
    print(summary_df.sort_values("sum_thr_mean", ascending=False).head(10))


if __name__ == "__main__":
    main()
