import numpy as np

def poisson_arrivals(n_users: int, rate: float):
    return np.random.poisson(lam=rate, size=n_users)

def clip_buffer(buffer_pkts, max_buffer_pkts: int):
    return np.minimum(buffer_pkts, max_buffer_pkts)
