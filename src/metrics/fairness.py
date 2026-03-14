import numpy as np

def jain_fairness(x):
    x = np.array(x, dtype=np.float64)
    if np.allclose(x, 0):
        return 0.0
    return (x.sum() ** 2) / (len(x) * (np.sum(x ** 2) + 1e-12))
