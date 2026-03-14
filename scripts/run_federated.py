import argparse

from src.utils.io import load_yaml, ensure_dir
from src.utils.seed import set_seed
from src.envs.multicell_prb_env import MultiCellPRBEnv
from src.rl.ppo_agent import build_ppo
from src.federated.fedavg import get_params, set_params, fedavg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/federated.yaml")
    args = ap.parse_args()

    cfg_fed = load_yaml(args.config)
    cfg_env = load_yaml("configs/env.yaml")

    set_seed(cfg_fed["seed"])

    rounds = int(cfg_fed["federated"]["rounds"])
    local_steps = int(cfg_fed["federated"]["local_timesteps_per_round"])
    save_path = cfg_fed["federated"]["save_global_path"]

    ensure_dir("/".join(save_path.split("/")[:-1]))

    # create 5 clients (cells)
    n_cells = int(cfg_env["env"]["n_cells"])
    envs = [MultiCellPRBEnv(cfg_env, cell_id=i) for i in range(n_cells)]
    models = [build_ppo(envs[i], cfg_fed["ppo"]) for i in range(n_cells)]

    global_params = get_params(models[0].policy)

    for r in range(rounds):
        print(f"\n===== Federated Round {r+1}/{rounds} =====")

        local_params = []
        for i, model in enumerate(models):
            set_params(model.policy, global_params)
            model.learn(total_timesteps=local_steps)
            local_params.append(get_params(model.policy))
            print(f"  [Client {i}] local training done")

        global_params = fedavg(local_params)
        print("  [Server] FedAvg aggregation done")

    set_params(models[0].policy, global_params)
    models[0].save(save_path)
    print(f"\n[OK] Saved global federated model at: {save_path}")


if __name__ == "__main__":
    main()
