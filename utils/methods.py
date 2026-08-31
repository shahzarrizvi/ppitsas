import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

def newey_west_bartlett_bandwidth(series):
    """
    Data-dependent Newey-West (1994) plug-in bandwidth for the Bartlett kernel.

    This follows the bwNeweyWest/NeweyWest pattern used in R's sandwich package
    without prewhitening:
    1) choose pilot truncation m = floor(4 * (n/100)^(2/9)),
    2) compute s0 and s1 from sample auto-covariances up to lag m,
    3) set bw = 1.1447 * ((s1/s0)^2)^(1/3) * n^(1/3),
    4) convert to an integer lag by floor(bw).
    """
    x = np.asarray(series, dtype=float).reshape(-1)
    n = x.size
    if n < 2:
        return 0.0
    
    m = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    m = max(0, min(m, n - 1))
    if m == 0:
        return 0.0

    centered = x - np.mean(x)
    sigma = np.empty(m + 1, dtype=float)
    for j in range(m + 1):
        sigma[j] = float(np.dot(centered[: n - j], centered[j:]) / n)

    s0 = float(sigma[0] + 2.0 * np.sum(sigma[1:]))
    s1 = float(2.0 * np.dot(np.arange(1, m + 1, dtype=float), sigma[1:]))

    if not np.isfinite(s0) or not np.isfinite(s1) or abs(s0) <= 1e-14:
        return 0.0

    bw = 1.1447 * (((s1 / s0) ** 2.0) ** (1.0 / 3.0)) * (n ** (1.0 / 3.0))
    if not np.isfinite(bw):
        return 0.0
    return max(float(bw), 0.0)

def default_newey_west_lag(series):
    bw = newey_west_bartlett_bandwidth(series = series)
    return int(np.floor(bw))

def newey_west_var_of_mean(series, max_lag):
    x = np.asarray(series, dtype=float).reshape(-1)
    n = len(x)
    if n < 2:
        return 0.0

    # If user does not provide a lag, use NW(1994) plug-in lag.
    lag = default_newey_west_lag(x) if max_lag is None else int(max_lag)
    lag = max(0, min(lag, n - 1))

    centered = x - x.mean()
    gamma0 = float(np.dot(centered, centered) / n)

    # Bartlett long-run variance estimate.
    omega = gamma0
    for ell in range(1, lag + 1):
        cov_ell = float(np.dot(centered[ell:], centered[:-ell]) / n)
        weight = 1.0 - ell / (lag + 1.0)  # Bartlett kernel
        omega += 2.0 * weight * cov_ell

    return max(omega / n, 0.0)

def process_data(X, Y, n_reg, n_rec, idx):
    X_reg = X[:n_reg, :].reshape(-1, 1)
    Y_reg = Y[:n_reg, :].reshape(-1, 1)
    f = LinearRegression().fit(X_reg, Y_reg)

    Y_reg = Y[:n_reg, idx].reshape(-1, 1)
    
    X_rec = X[n_reg:n_reg + n_rec, idx].reshape(-1, 1)
    Y_rec = Y[n_reg:n_reg + n_rec, idx].reshape(-1, 1)

    Y_est = Y[n_rec + n_reg:, idx].reshape(-1, 1)
    X_est = X[n_rec + n_reg:, idx].reshape(-1, 1)

    f_rec = f.predict(X_rec)
    f_est = f.predict(X_est)

    return Y_reg, Y_rec, Y_est, f_rec, f_est

def cla(Y_reg, Y_rec, Y_est, f_rec, f_est, alpha = 0.05):
    Y_obs = np.vstack([Y_reg, Y_rec])
    n = len(Y_obs)
    
    theta_hat = np.mean(Y_obs)
    se = np.sqrt(np.var(Y_obs, ddof = 1) / n)
    z = stats.norm.ppf(1 - alpha / 2)

    return theta_hat, theta_hat - z*se, theta_hat + z*se

def iwi(Y_reg, Y_rec, Y_est, f_rec, f_est, alpha = 0.05):
    Y_new = np.vstack([Y_rec, f_est])
    n = len(Y_new)

    theta_hat = np.mean(Y_new)
    se = np.sqrt(np.var(Y_new, ddof = 1) / n)
    z = stats.norm.ppf(1 - alpha / 2)

    return theta_hat, theta_hat - z*se, theta_hat + z*se

def ppi(Y_reg, Y_rec, Y_est, f_rec, f_est, alpha = 0.05):
    n, m = len(Y_rec), len(f_est)
    R = Y_rec - f_rec
    
    theta_hat = np.mean(f_est) + np.mean(R)
    se = np.sqrt(np.var(f_est, ddof = 1) / m + np.var(R, ddof = 1) / n)
    z = stats.norm.ppf(1 - alpha / 2)

    return theta_hat, theta_hat - z * se, theta_hat + z * se

def hac(Y_reg, Y_rec, Y_est, f_rec, f_est, alpha = 0.05, max_lag = None):
    Y_obs = np.vstack([Y_reg, Y_rec])
    n = len(Y_obs)

    theta_hat = np.mean(Y_obs)

    var = newey_west_var_of_mean(Y_obs, max_lag = max_lag)
    se = np.sqrt(var)

    z = stats.norm.ppf(1 - alpha / 2)
    return theta_hat, theta_hat - z * se, theta_hat + z * se

def ppitsas(Y_reg, Y_rec, Y_est, f_rec, f_est, alpha = 0.05, max_lag = None):
    n, m = len(Y_rec), len(f_est)
    R = Y_rec - f_rec

    theta_hat = np.mean(f_est) + np.mean(R)

    var_f = newey_west_var_of_mean(f_est, max_lag = max_lag)
    var_R = newey_west_var_of_mean(R, max_lag = max_lag)
    se = np.sqrt(var_f + var_R)

    z = stats.norm.ppf(1 - alpha / 2)
    return theta_hat, theta_hat - z * se, theta_hat + z * se

def ora(Y_reg, Y_rec, Y_est, f_rec, f_est, alpha = 0.05, max_lag = None):
    Y_ora = np.vstack([Y_reg, Y_rec, Y_est])
    n = len(Y_ora)

    theta_hat = np.mean(Y_ora)

    var = newey_west_var_of_mean(Y_ora, max_lag = max_lag)
    se = np.sqrt(var)

    z = stats.norm.ppf(1 - alpha / 2)
    return theta_hat, theta_hat - z * se, theta_hat + z * se