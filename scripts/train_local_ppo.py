import argparse

from src.utils.io import load_yaml, ensure_dir
from src.utils.seed import set_seed
from src.envs.multicell_prb_env import MultiCellPRBEnv
from src.rl.ppo_agent import build_ppo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/train_ppo.yaml")
    args = ap.parse_args()

    cfg_train = load_yaml(args.config)
    cfg_env = load_yaml("configs/env.yaml")

    set_seed(cfg_train["seed"])

    env = MultiCellPRBEnv(cfg_env, cell_id=0)
    model = build_ppo(env, cfg_train["ppo"])

    total_steps = int(cfg_train["train"]["total_timesteps"])
    save_path = cfg_train["train"]["save_path"]

    ensure_dir("/".join(save_path.split("/")[:-1]))
    model.learn(total_timesteps=total_steps)
    model.save(save_path)

    print(f"[OK] Saved local PPO model at: {save_path}")


if __name__ == "__main__":
    main()
