import sys
from pathlib import Path

root = Path.cwd().parent
sys.path.insert(0, str(root))

from utils.methods import *
from utils.sampling import *
from scipy.integrate import quad

import pickle

def conditional_moments(x, cap = 16500.0, noise_std = 1.0):
    a = -x / noise_std
    b = (cap - x) / noise_std

    delta_cdf = stats.norm.cdf(b) - stats.norm.cdf(a)

    phi_a = stats.norm.pdf(a)
    phi_b = stats.norm.pdf(b)

    first_moment = (x * delta_cdf
                    + noise_std * (phi_a - phi_b)
                    + cap * stats.norm.cdf(-b)
    ) / cap

    second_moment = ((x**2 + noise_std**2) * delta_cdf
        + x * noise_std * phi_a
        - noise_std * (x + cap) * phi_b
        + cap**2 * stats.norm.cdf(-b)
    ) / cap**2

    return first_moment, second_moment

def mean_variance(s, cap=16500.0, noise_std=1.0, z_limit=10.0, epsabs=1e-11,
        epsrel=1e-11):

    a_s = s.sum() + 10
    def conditional_moments_from_z(z):
        x = a_s + np.exp(z)
        mu = x**2

        return conditional_moments(x**2, cap = cap, noise_std = noise_std)

    def first_moment_integrand(z):
        mean_y, _ = conditional_moments_from_z(z)
        return float(mean_y) * stats.norm.pdf(z)

    def second_moment_integrand(z):
        _, second_moment_y = conditional_moments_from_z(z)
        return float(second_moment_y) * stats.norm.pdf(z)

    mean, mean_error = quad(first_moment_integrand, -z_limit, z_limit,
                                 epsabs=epsabs, epsrel=epsrel, limit=300)

    second_moment, second_error = quad(second_moment_integrand, -z_limit,
                                              z_limit, epsabs=epsabs, 
                                              epsrel=epsrel, limit=300)

    # Both Y and Y^2 are bounded by 1, so the omitted Gaussian-tail
    # contribution is at most P(|Z| > z_limit).
    tail_bound = 2.0 * (1 - stats.norm.cdf(z_limit))

    mean_error = mean_error + tail_bound
    second_moment_error = second_error + tail_bound

    variance = second_moment - mean**2

    # If |E[Y] - mean_y| <= mean_error, then
    # |E[Y]^2 - mean_y^2|
    # <= mean_error * (2*|mean_y| + mean_error).
    variance_error = second_moment_error + mean_error * (2.0 * abs(mean) + mean_error)

    return mean, variance

grid = np.linspace(0, 1, 11)
x, y = np.meshgrid(grid, grid, indexing="ij")
S = np.column_stack((x.ravel(), y.ravel()))

ell_S = 0.1
ell_T = 10

n_reg = 50
n_rec = 3950
n_est = 4 * (n_reg + n_rec)
T = np.arange(n_reg + n_rec + n_est).reshape(-1, 1)

# Please note that the make_heavy_sampler function in utils was edited 
sampler = make_heavy_sampler(ell_S, ell_T, S, T, b = 10, noise_std = 1)

n_sim = 100
methods = [cla, iwi, ppi, hac, ppitsas, ora]
valids = {method: np.zeros((len(S), n_sim)) for method in methods}
widths = {method: np.zeros((len(S), n_sim)) for method in methods}
sqerrs = {method: np.zeros((len(S), n_sim)) for method in methods}
estims = {method: np.zeros((len(S), n_sim)) for method in methods}
lowers = {method: np.zeros((len(S), n_sim)) for method in methods}
uppers = {method: np.zeros((len(S), n_sim)) for method in methods}
for i in range(n_sim):
    X, Y = sampler(seed = i)
    Y = np.minimum(np.maximum(Y, 0), 16500) / 16500

    if i % (n_sim // 10) == 0: 
        print(i, end = '\t\t\t')
        print('cla      iwi      ppi      hac      ppitsas  ora')
    for j in range(len(S)):
        s = S[j, None]
        mu, var = mean_variance(s)
    
        # Process data
        Y_reg, Y_rec, Y_est, f_rec, f_est = process_data(X, Y, n_reg, n_rec, j)
    
        for method in methods:
            theta_hat, lo, hi = method(Y_reg, Y_rec, Y_est, f_rec, f_est)
            estims[method][j][i] = theta_hat
            lowers[method][j][i] = lo
            uppers[method][j][i] = hi
            
            valids[method][j][i] = (lo <= mu <= hi)
            widths[method][j][i] = (hi - lo) / mu
            sqerrs[method][j][i] = ( (theta_hat - mu) / mu )**2
        
        if i % (n_sim // 10) == 0 and i != 0:
            print(s, end = '\t')
            cla_cvg = np.mean(valids[cla][j][:i])
            iwi_cvg = np.mean(valids[iwi][j][:i])
            ppi_cvg = np.mean(valids[ppi][j][:i])
            hac_cvg = np.mean(valids[hac][j][:i])
            ppitsas_cvg = np.mean(valids[ppitsas][j][:i])
            ora_cvg = np.mean(valids[ora][j][:i])
            print(f"{cla_cvg:.4f}  ", f"{iwi_cvg:.4f}  ", f"{ppi_cvg:.4f}  ", 
                  f"{hac_cvg:.4f}  ", f"{ppitsas_cvg:.4f}  ", f"{ora_cvg:.4f}")
    
    with open("output/more-extreme-weather/valids.pkl", "wb") as f:
        pickle.dump(valids, f)
    with open("output/more-extreme-weather/widths.pkl", "wb") as f:
        pickle.dump(widths, f)
    with open("output/more-extreme-weather/sqerrs.pkl", "wb") as f:
        pickle.dump(sqerrs, f)
    with open("output/more-extreme-weather/estims.pkl", "wb") as f:
        pickle.dump(estims, f)
    with open("output/more-extreme-weather/lowers.pkl", "wb") as f:
        pickle.dump(lowers, f)
    with open("output/more-extreme-weather/uppers.pkl", "wb") as f:
        pickle.dump(uppers, f)
