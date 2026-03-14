import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.envs.channel_models import sinr_to_cqi, spectral_efficiency_from_cqi
from src.envs.traffic_models import poisson_arrivals, clip_buffer
from src.envs.reward import compute_reward
from src.metrics.fairness import jain_fairness


class MultiCellPRBEnv(gym.Env):
    """
    Multi-cell PRB scheduling env (per-cell instance).

    Fixed:
      - N_USERS = 10
      - K = 3 users scheduled each step
      - N_CELLS = 5 (for interference coupling)

    Observation:
      [CQI(10), buffer(10), interference(1), load(1)] -> length 22

    Action:
      MultiDiscrete([10,10,10]) -> select 3 users
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: dict, cell_id: int = 0):
        super().__init__()
        self.cfg = cfg
        self.cell_id = cell_id

        env_cfg = cfg["env"]
        self.n_cells = int(env_cfg["n_cells"])
        self.n_users = int(env_cfg["n_users"])
        self.k = int(env_cfg["k_schedule"])
        self.n_prbs = int(env_cfg["n_prbs"])
        self.episode_len = int(env_cfg["episode_len"])

        self.packet_size = float(env_cfg["traffic"]["packet_size"])
        self.max_buffer_pkts = int(env_cfg["traffic"]["max_buffer_pkts"])

        self.sinr_noise_std = float(env_cfg["channel"]["sinr_noise_std"])

        # ---------------- NON-IID PER CELL CONFIG ----------------
        non_iid = env_cfg.get("non_iid", {})
        self.non_iid_enabled = bool(non_iid.get("enabled", False))

        if self.non_iid_enabled:
            self.arrival_rate = float(non_iid["arrival_rate_by_cell"][self.cell_id])
            self.sinr_min_db = float(non_iid["sinr_min_db_by_cell"][self.cell_id])
            self.sinr_max_db = float(non_iid["sinr_max_db_by_cell"][self.cell_id])
            self.coupling = float(non_iid["coupling_by_cell"][self.cell_id])
        else:
            self.arrival_rate = float(env_cfg["traffic"].get("arrival_rate", 2.0))
            self.sinr_min_db = float(env_cfg["channel"].get("sinr_min_db", -5.0))
            self.sinr_max_db = float(env_cfg["channel"].get("sinr_max_db", 25.0))
            self.coupling = float(env_cfg["interference"].get("base_coupling", 0.15))

        r_cfg = cfg["reward"]
        self.alpha_thr = float(r_cfg["alpha_thr"])
        self.beta_queue = float(r_cfg["beta_queue"])
        self.gamma_fair = float(r_cfg["gamma_fair"])
        self.dup_penalty = float(r_cfg["dup_penalty"])

        # action: choose 3 users
        self.action_space = spaces.MultiDiscrete([self.n_users] * self.k)

        # obs: CQI(10), buffer(10), interference(1), load(1)
        obs_dim = 2 * self.n_users + 2
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.t = 0
        self.buffer = np.zeros(self.n_users, dtype=np.float32)
        self.last_thr = np.zeros(self.n_users, dtype=np.float32)

        # global cell loads (used to compute interference)
        self.cell_loads = np.zeros(self.n_cells, dtype=np.float32)
        self.sinr_db = np.zeros(self.n_users, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.buffer[:] = 0.0
        self.last_thr[:] = 0.0

        # initialize other cells with random load
        self.cell_loads = np.random.uniform(0.1, 0.9, size=self.n_cells).astype(np.float32)

        self._update_channel()
        return self._get_obs(), {}

    def _cell_interference(self):
        if self.n_cells <= 1:
            return 0.0
        others = np.delete(self.cell_loads, self.cell_id)
        inter = float(np.mean(others))
        return self.coupling * inter

    def _update_channel(self):
        base = np.random.uniform(self.sinr_min_db, self.sinr_max_db, size=self.n_users)
        noise = np.random.normal(0.0, self.sinr_noise_std, size=self.n_users)
        inter = self._cell_interference()
        self.sinr_db = (base + noise - 10.0 * inter).astype(np.float32)

    def _get_obs(self):
        cqi = sinr_to_cqi(self.sinr_db).astype(np.float32) / 15.0
        buf = (self.buffer / (self.max_buffer_pkts + 1e-6)).astype(np.float32)
        inter = np.array([self._cell_interference()], dtype=np.float32)
        load = np.array([float(np.mean(buf))], dtype=np.float32)
        return np.concatenate([cqi, buf, inter, load], axis=0).astype(np.float32)

    def step(self, action):
        self.t += 1

        # arrivals
        arrivals = poisson_arrivals(self.n_users, self.arrival_rate).astype(np.float32)
        self.buffer += arrivals
        self.buffer = clip_buffer(self.buffer, self.max_buffer_pkts).astype(np.float32)

        # channel update
        self._update_channel()

        chosen = list(map(int, action))
        unique_chosen = list(dict.fromkeys(chosen))

        # If duplicates happened, fill remaining slots with random missing users
        if len(unique_chosen) < self.k:
            missing = [u for u in range(self.n_users) if u not in unique_chosen]
            np.random.shuffle(missing)
            unique_chosen += missing[: (self.k - len(unique_chosen))]

        dup_count = 0  # no penalty anymore


        # allocate PRBs equally among chosen users
        prb_each = self.n_prbs // max(1, len(unique_chosen))

        cqi = sinr_to_cqi(self.sinr_db)
        se = spectral_efficiency_from_cqi(cqi)  # bits/s/Hz proxy

        thr = np.zeros(self.n_users, dtype=np.float32)

        for u in unique_chosen:
            # service capacity proxy: pkts served per step ~ prb_each
            served_pkts = min(self.buffer[u], prb_each * 0.5)
            self.buffer[u] -= served_pkts

            # throughput proxy
            thr[u] = float(served_pkts * self.packet_size * (se[u] / 6.0))

        self.buffer = np.clip(self.buffer, 0.0, self.max_buffer_pkts)
        self.last_thr = thr.copy()

        sum_thr = float(np.sum(thr)) / 1e6
  # scale to "Mbps-ish"

        avg_queue = float(np.mean(self.buffer))
        fairness = float(jain_fairness(thr + 1e-6))

        reward = compute_reward(
            sum_thr=sum_thr,
            avg_queue=avg_queue,
            fairness=fairness,
            alpha_thr=self.alpha_thr,
            beta_queue=self.beta_queue,
            gamma_fair=self.gamma_fair,
        )

        # duplicate action penalty
        reward -= self.dup_penalty * float(dup_count)


        # update cell load (for interference seen by others)
        self.cell_loads[self.cell_id] = float(np.mean(self.buffer) / (self.max_buffer_pkts + 1e-6))

        terminated = False
        truncated = self.t >= self.episode_len

        info = {
            "sum_thr": sum_thr,
            "avg_queue": avg_queue,
            "fairness": fairness,
            "dup_count": dup_count,
        }

        return self._get_obs(), float(reward), terminated, truncated, info
