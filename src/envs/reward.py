def compute_reward(sum_thr, avg_queue, fairness, alpha_thr, beta_queue, gamma_fair):
    return alpha_thr * sum_thr - beta_queue * avg_queue + gamma_fair * fairness
