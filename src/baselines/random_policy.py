import numpy as np

def random_schedule(n_users: int, k: int):
    return np.random.choice(n_users, size=k, replace=False)
