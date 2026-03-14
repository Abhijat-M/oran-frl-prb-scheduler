import numpy as np

class RoundRobinScheduler:
    def __init__(self, n_users: int, k: int):
        self.n_users = n_users
        self.k = k
        self.ptr = 0

    def act(self):
        users = [(self.ptr + i) % self.n_users for i in range(self.k)]
        self.ptr = (self.ptr + self.k) % self.n_users
        return np.array(users, dtype=np.int64)
