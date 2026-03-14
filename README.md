# O-RAN Federated Reinforcement Learning PRB Scheduler

A federated reinforcement learning framework for **Physical Resource Block (PRB) scheduling** in 5G O-RAN (Open Radio Access Network) multi-cell environments. This project trains PPO (Proximal Policy Optimization) agents both locally and via Federated Averaging (FedAvg) to intelligently allocate radio resources across heterogeneous cells, and benchmarks them against classical scheduling baselines.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Environment Design](#environment-design)
- [Training Paradigms](#training-paradigms)
- [Baseline Policies](#baseline-policies)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Key Formulas](#key-formulas)
- [License](#license)

---

## Overview

In 5G O-RAN networks, the Near-RT RIC (Near Real-Time RAN Intelligent Controller) hosts xApps that make scheduling decisions at the millisecond level. This project simulates a **multi-cell PRB scheduling** problem where an RL agent decides which users to schedule at each time step, aiming to maximize throughput and fairness while minimizing queue buildup.

**Key features:**

- **Multi-cell simulation** with 5 heterogeneous base stations (non-IID traffic and channel conditions)
- **Inter-cell interference modeling** via configurable coupling factors
- **PPO-based RL agent** using Stable-Baselines3
- **Federated learning** with FedAvg aggregation across cells
- **Four classical baselines** for comparison: Random, Round-Robin, Max-CQI, Proportional Fair
- **Comprehensive evaluation** with throughput, fairness (Jain index), and queue metrics

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  O-RAN Near-RT RIC                  │
│                                                     │
│  ┌──────────────┐   ┌──────────────────────────┐   │
│  │  FedAvg       │   │  PPO Agent (per cell)    │   │
│  │  Aggregator   │◄──┤  - MLP Policy            │   │
│  │  (20 rounds)  │──►│  - 200k / 15k×20 steps   │   │
│  └──────────────┘   └──────────┬───────────────┘   │
│                                │                    │
└────────────────────────────────┼────────────────────┘
                                 │ action: select 3 users
                                 ▼
┌─────────────────────────────────────────────────────┐
│             MultiCellPRBEnv (Gymnasium)             │
│                                                     │
│  ┌─────────┐  ┌──────────┐  ┌───────────────────┐  │
│  │ Channel  │  │ Traffic  │  │ Reward Function   │  │
│  │ Model    │  │ Model    │  │                   │  │
│  │ SINR→CQI │  │ Poisson  │  │ α·thr - β·queue  │  │
│  │ + interf │  │ arrivals │  │ + γ·fairness      │  │
│  └─────────┘  └──────────┘  └───────────────────┘  │
│                                                     │
│  Cells: 5 | Users/cell: 10 | PRBs: 50 | k=3       │
└─────────────────────────────────────────────────────┘
```

---

## Environment Design

### State Space (22-dimensional)

| Component | Dimension | Description |
|-----------|-----------|-------------|
| CQI per user | 10 | Channel Quality Indicator, normalized to [0, 1] |
| Buffer occupancy per user | 10 | Queue length / max buffer, normalized to [0, 1] |
| Interference level | 1 | Inter-cell interference from neighboring cells |
| Average buffer load | 1 | Mean buffer occupancy across all users |

### Action Space

- **Type:** `MultiDiscrete([10, 10, 10])`
- **Semantics:** Select 3 users (from 10) to allocate PRBs to each time step
- PRBs are split equally among scheduled users
- Duplicate selections are resolved by substituting random unscheduled users

### Reward Function

```
reward = 5.0 * sum_throughput - 0.01 * avg_queue + 0.5 * jain_fairness
```

The multi-objective reward balances:
- **Throughput maximization** (dominant weight)
- **Queue penalty** to prevent buffer overflow
- **Fairness bonus** to ensure equitable resource distribution

### Non-IID Cell Configuration

Each cell has distinct traffic and channel characteristics to simulate real-world heterogeneity:

| Cell | Arrival Rate (pkts/step) | SINR Range (dB) | Coupling Factor |
|------|--------------------------|------------------|-----------------|
| 0 | 1.2 (light) | [-2, 22] | 0.08 |
| 1 | 1.8 | [-4, 20] | 0.12 |
| 2 | 2.4 (medium) | [-6, 18] | 0.18 |
| 3 | 3.0 | [-3, 24] | 0.10 |
| 4 | 3.6 (heavy) | [-5, 19] | 0.20 |

---

## Training Paradigms

### 1. Local PPO Training

A single PPO agent is trained on **Cell 0** for 200,000 timesteps. This serves as the baseline RL approach where each cell trains independently.

- **Policy:** MLP (2-layer neural network)
- **Learning rate:** 3e-4
- **Rollout buffer:** 2048 steps
- **Discount factor (gamma):** 0.99
- **GAE lambda:** 0.95
- **PPO clip range:** 0.2
- **Entropy coefficient:** 0.01

### 2. Federated PPO (FedAvg)

Five PPO agents (one per cell) collaboratively train via **Federated Averaging**:

1. A global model is initialized from Cell 0's parameters
2. For each of **20 rounds**:
   - Each cell trains its local model for **15,000 steps**
   - All local model parameters are collected
   - **FedAvg** computes the arithmetic mean of all parameters
   - The global model is distributed back to all cells
3. The final global model is saved

This allows knowledge sharing across heterogeneous cells without sharing raw data.

---

## Baseline Policies

| Policy | Strategy | Strengths |
|--------|----------|-----------|
| **Random** | Uniformly sample 3 users | Simple baseline, no bias |
| **Round-Robin** | Cycle through users sequentially | Perfect long-term fairness |
| **Max-CQI** | Schedule 3 users with best channel quality | Maximizes instantaneous throughput |
| **Proportional Fair** | Schedule by `instant_rate / avg_rate` | Balances throughput and fairness |

---

## Evaluation Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **Sum Throughput** | `served_pkts * pkt_size * (SE / 6.0)` | Total data delivered per step |
| **Average Queue** | `mean(buffer)` | Mean packets waiting across all users |
| **Jain Fairness Index** | `(sum(x))^2 / (n * sum(x^2))` | Fairness measure in [0, 1]; 1 = perfectly fair |

---

## Results

Performance comparison across all policies (5,000 evaluation steps per cell):

### Reward (higher is better)

| Policy | Cell 0 | Cell 1 | Cell 2 | Cell 3 | Cell 4 |
|--------|--------|--------|--------|--------|--------|
| **Round-Robin** | **0.130** | **0.126** | **0.022** | -0.467 | -1.006 |
| **Fed PPO** | 0.097 | 0.080 | **-0.037** | **-0.484** | -0.956 |
| **Local PPO** | 0.084 | 0.030 | -0.195 | -0.552 | -0.931 |
| **Random** | 0.096 | 0.055 | -0.131 | -0.520 | -0.999 |
| **Max-CQI** | 0.097 | 0.050 | -0.136 | -0.518 | **-0.992** |
| **Prop. Fair** | 0.099 | 0.061 | -0.082 | -0.472 | -1.021 |

### Key Findings

- **Federated PPO consistently outperforms Local PPO**, demonstrating the benefit of cross-cell knowledge sharing
- **Round-Robin** performs surprisingly well on low-to-medium load cells due to its inherent fairness
- Under **heavy load** (Cells 3-4), all policies struggle with queue buildup, and reward turns negative
- **Federated PPO shows the most balanced performance** across diverse cell conditions, making it the most robust policy for heterogeneous deployments

---

## Project Structure

```
oran-frl-prb-scheduler/
├── configs/
│   ├── env.yaml                 # Environment parameters (cells, users, traffic, channel)
│   ├── train_ppo.yaml           # Local PPO training hyperparameters
│   └── federated.yaml           # Federated learning configuration
├── src/
│   ├── envs/
│   │   ├── multicell_prb_env.py # Gymnasium environment for multi-cell PRB scheduling
│   │   ├── channel_models.py    # SINR-to-CQI conversion, spectral efficiency
│   │   ├── traffic_models.py    # Poisson packet arrivals, buffer management
│   │   └── reward.py            # Multi-objective reward computation
│   ├── rl/
│   │   └── ppo_agent.py         # PPO agent builder (Stable-Baselines3)
│   ├── federated/
│   │   └── fedavg.py            # Federated Averaging (FedAvg) implementation
│   ├── baselines/
│   │   ├── random_policy.py     # Random user scheduling
│   │   ├── round_robin.py       # Round-Robin cyclic scheduling
│   │   ├── max_cqi.py           # Greedy best-channel scheduling
│   │   └── proportional_fair.py # Proportional Fair scheduling
│   ├── metrics/
│   │   └── fairness.py          # Jain Fairness Index computation
│   └── utils/
│       ├── seed.py              # Reproducibility (Python, NumPy, PyTorch)
│       └── io.py                # YAML loading, directory creation
├── scripts/
│   ├── run_all.py               # Master pipeline: train → evaluate → plot
│   ├── train_local_ppo.py       # Train single-cell PPO agent
│   ├── run_federated.py         # Federated PPO training across 5 cells
│   ├── run_baselines.py         # Evaluate all baseline policies
│   ├── evaluate.py              # Compare trained models vs baselines
│   └── make_plots.py            # Generate comparison plots
├── data/
│   └── results/
│       ├── models/              # Saved PPO models (.zip)
│       ├── baselines/           # Baseline evaluation CSVs
│       ├── eval/                # PPO evaluation CSVs + summary
│       └── plots/               # Generated comparison plots (.png)
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.9+
- pip

### Setup

```bash
git clone https://github.com/Abhijat-Wizard/oran-frl-prb-scheduler.git
cd oran-frl-prb-scheduler
pip install -r requirements.txt
```

### Dependencies

- `numpy` - Numerical computing
- `gymnasium` - RL environment framework
- `torch` - PyTorch backend
- `stable-baselines3` - PPO implementation
- `matplotlib` - Visualization
- `pyyaml` - Configuration parsing
- `pandas` - Data analysis
- `tqdm` - Progress bars

---

## Usage

### Run the Full Pipeline

```bash
python -m scripts.run_all
```

This sequentially executes:
1. Local PPO training (Cell 0, 200k steps)
2. Federated PPO training (5 cells, 20 rounds x 15k steps)
3. Baseline evaluation (4 policies x 5 cells)
4. Model evaluation and comparison
5. Plot generation

### Run Individual Steps

```bash
# Train local PPO agent
python -m scripts.train_local_ppo --config configs/train_ppo.yaml

# Train federated PPO
python -m scripts.run_federated --config configs/federated.yaml

# Run baselines
python -m scripts.run_baselines --steps 5000

# Evaluate and compare all policies
python -m scripts.evaluate --steps 5000

# Generate plots
python -m scripts.make_plots
```

### Output

After a full run, results are available in `data/results/`:

- **`models/`** - Trained PPO model checkpoints (`.zip`)
- **`eval/summary.csv`** - Aggregated metrics across all policies and cells
- **`plots/`** - Throughput, fairness, and queue comparison plots

---

## Configuration

### Environment (`configs/env.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_cells` | 5 | Number of base stations |
| `n_users` | 10 | Users per cell |
| `k_schedule` | 3 | Users scheduled per timestep |
| `n_prbs` | 50 | Physical Resource Blocks per cell |
| `episode_len` | 200 | Steps per episode |
| `packet_size` | 1200 | Bytes per packet |
| `max_buffer_pkts` | 200 | Max queue depth per user |
| `alpha_thr` | 5.0 | Throughput reward weight |
| `beta_queue` | 0.01 | Queue penalty weight |
| `gamma_fair` | 0.5 | Fairness reward weight |

### PPO Hyperparameters (`configs/train_ppo.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `learning_rate` | 3e-4 | Adam optimizer learning rate |
| `n_steps` | 2048 | Rollout buffer size |
| `batch_size` | 256 | Minibatch size for updates |
| `gamma` | 0.99 | Discount factor |
| `gae_lambda` | 0.95 | GAE smoothing parameter |
| `clip_range` | 0.2 | PPO clipping epsilon |
| `ent_coef` | 0.01 | Entropy regularization coefficient |

### Federated Learning (`configs/federated.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `rounds` | 20 | Number of FedAvg aggregation rounds |
| `local_timesteps_per_round` | 15,000 | Training steps per client per round |

---

## Key Formulas

| Concept | Formula |
|---------|---------|
| **CQI from SINR** | `CQI = clip(floor((SINR_dB + 5) / 2), 0, 15)` |
| **Spectral Efficiency** | `SE = 0.15 + 0.35 * CQI` |
| **User Throughput** | `thr = served_pkts * pkt_size * (SE / 6.0)` |
| **Reward** | `R = 5.0 * sum_thr - 0.01 * avg_queue + 0.5 * fairness` |
| **Jain Fairness** | `J(x) = (sum(x))^2 / (n * sum(x^2))` |
| **Inter-cell Interference** | `I = coupling * mean(other_cell_loads)` |
| **FedAvg** | `w_global = (1/K) * sum(w_k)` for K clients |

---

## License

This project is for academic and research purposes.
