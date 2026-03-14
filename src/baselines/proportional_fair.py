import numpy as np

class ProportionalFairScheduler:
    def __init__(self, n_users: int, k: int, eps: float = 1e-6):
        self.n_users = n_users
        self.k = k
        self.eps = eps
        self.avg_rate = np.ones(n_users, dtype=np.float32) * 1e-3

    def act(self, inst_rate: np.ndarray):
        metric = inst_rate / (self.avg_rate + self.eps)
        chosen = np.argsort(-metric)[:self.k]
        return chosen.astype(np.int64)

    def update(self, achieved_rate: np.ndarray, tau: float = 0.9):
        self.avg_rate = tau * self.avg_rate + (1 - tau) * achieved_rate
