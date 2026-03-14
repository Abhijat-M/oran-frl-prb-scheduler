import numpy as np

def sinr_to_cqi(sinr_db: np.ndarray):
    cqi = np.floor((sinr_db + 5.0) / 2.0)
    return np.clip(cqi, 0, 15).astype(np.int32)

def spectral_efficiency_from_cqi(cqi: np.ndarray):
    return 0.15 + 0.35 * cqi
