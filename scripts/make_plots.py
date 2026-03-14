import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.io import ensure_dir


def plot_metric(files, metric: str, out_path: str, title: str):
    plt.figure()
    for f in files:
        df = pd.read_csv(f)
        label = os.path.basename(f).replace(".csv", "")
        y = df[metric].rolling(window=50, min_periods=1).mean()
        plt.plot(df["t"], y, label=label)

    plt.title(title)
    plt.xlabel("t")
    plt.ylabel(metric)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    ensure_dir("data/results/plots")

    baseline_files = glob.glob("data/results/baselines/*.csv")
    eval_files = glob.glob("data/results/eval/*.csv")
    eval_files = [f for f in eval_files if "summary" not in f]

    if baseline_files:
        plot_metric(baseline_files, "sum_thr",
                    "data/results/plots/baselines_sum_thr.png",
                    "Baselines: Sum Throughput")
        plot_metric(baseline_files, "fairness",
                    "data/results/plots/baselines_fairness.png",
                    "Baselines: Jain Fairness")
        plot_metric(baseline_files, "avg_queue",
                    "data/results/plots/baselines_avg_queue.png",
                    "Baselines: Avg Queue")

    if eval_files:
        plot_metric(eval_files, "sum_thr",
                    "data/results/plots/ppo_sum_thr.png",
                    "PPO (Local vs Federated): Sum Throughput")
        plot_metric(eval_files, "fairness",
                    "data/results/plots/ppo_fairness.png",
                    "PPO (Local vs Federated): Jain Fairness")
        plot_metric(eval_files, "avg_queue",
                    "data/results/plots/ppo_avg_queue.png",
                    "PPO (Local vs Federated): Avg Queue")

    print("[OK] Plots saved in data/results/plots/")


if __name__ == "__main__":
    main()
