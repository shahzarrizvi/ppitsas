import pickle

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def sample(T, rho, seed = None):
    """
    Stationary AR(1) with marginal N(0, 1).
    """
    rng = np.random.default_rng(seed)
    
    x = np.empty(T)
    x[0] = rng.normal()

    for t in range(1, T):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho**2) * rng.normal()
    return x

n_sim = 10000

n_trn = 100
n_rec = 900
n_est = 4000
rho = 0.95
T = n_trn + n_rec + n_est

est_idx_chunk = np.arange(n_est)
trn_idx_chunk = np.arange(n_est, n_est + n_trn)
rec_idx_chunk = np.arange(n_est + n_trn, T)

est_idx_inter = np.arange(n_est)
trn_idx_inter = np.arange(n_est, T, (n_trn + n_rec) // n_trn)
rec_idx_inter = np.setdiff1d(np.arange(n_est, T), trn_idx_inter)

chunk_biases = np.zeros(n_sim)
chunk_estims = np.zeros(n_sim)
chunk_thetas = np.zeros(n_sim)
inter_biases = np.zeros(n_sim)
inter_estims = np.zeros(n_sim)
inter_thetas = np.zeros(n_sim)
for i in range(n_sim):
    x = sample(T, rho, seed = i).reshape(-1, 1)
    y = x**2

    # Fit predictor using chunk strategy.
    f = LinearRegression().fit(x[trn_idx_chunk], y[trn_idx_chunk])
    a = f.intercept_[0]
    b = f.coef_[0, 0]

    # Compute true bias, estimated bias, and PPI estimator.
    true_bias = np.mean(f.predict(x[est_idx_chunk]) - y[est_idx_chunk]) # 1 - a
    rect_bias = np.mean(f.predict(x[rec_idx_chunk]) - y[rec_idx_chunk])
    
    y_hat = f.predict(x[est_idx_chunk])
    theta_hat = np.mean(y_hat) - rect_bias
        
    chunk_biases[i] = true_bias
    chunk_estims[i] = rect_bias
    chunk_thetas[i] = theta_hat

    # Fit predictor using interleave strategy.
    f = LinearRegression().fit(x[trn_idx_inter], y[trn_idx_inter])
    a = f.intercept_[0]
    b = f.coef_[0, 0]
    
    # Compute true bias, estimated bias, and PPI estimator.
    true_bias = np.mean(f.predict(x[est_idx_inter]) - y[est_idx_inter]) # 1 - a
    rect_bias = np.mean(f.predict(x[rec_idx_inter]) - y[rec_idx_inter])
    
    y_hat = f.predict(x[est_idx_inter])
    theta_hat = np.mean(y_hat) - rect_bias
        
    inter_biases[i] = true_bias
    inter_estims[i] = rect_bias
    inter_thetas[i] = theta_hat

with open("output/data-splitting/chunk_biases.pkl", "wb") as f:
    pickle.dump(chunk_biases, f)
with open("output/data-splitting/chunk_estims.pkl", "wb") as f:
    pickle.dump(chunk_estims, f)
with open("output/data-splitting/chunk_thetas.pkl", "wb") as f:
    pickle.dump(chunk_thetas, f)
with open("output/data-splitting/inter_biases.pkl", "wb") as f:
    pickle.dump(inter_biases, f)
with open("output/data-splitting/inter_estims.pkl", "wb") as f:
    pickle.dump(inter_estims, f)
with open("output/data-splitting/inter_thetas.pkl", "wb") as f:
    pickle.dump(inter_thetas, f)