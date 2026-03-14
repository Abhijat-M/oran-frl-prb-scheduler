import numpy as np

def max_cqi_schedule(cqi: np.ndarray, k: int):
    idx = np.argsort(-cqi)[:k]
    return idx.astype(np.int64)
