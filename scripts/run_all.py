import subprocess
import sys

def run(cmd: list[str]):
    print("\n" + "=" * 80)
    print("RUN:", " ".join(cmd))
    print("=" * 80 + "\n")
    subprocess.check_call(cmd, shell=False)

def main():
    py = sys.executable  # uses current python env

    # 1) Train Local PPO
    run([py, "-m", "scripts.train_local_ppo"])

    # 2) Train Federated PPO
    run([py, "-m", "scripts.run_federated"])

    # 3) Run Baselines
    run([py, "-m", "scripts.run_baselines", "--steps", "5000"])

    # 4) Evaluate (Local vs Fed vs Baselines)
    run([py, "-m", "scripts.evaluate", "--steps", "5000"])

    # 5) Generate Plots
    run([py, "-m", "scripts.make_plots"])

    print("\n✅ ALL DONE!")
    print("Check:")
    print("  data/results/eval/summary.csv")
    print("  data/results/plots/*.png")
    print("  data/results/models/*.zip")

if __name__ == "__main__":
    main()
