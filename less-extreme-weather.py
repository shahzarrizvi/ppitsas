import sys
from pathlib import Path

root = Path.cwd().parent
sys.path.insert(0, str(root))

from utils.methods import *
from utils.sampling import *
from scipy.integrate import quad

import pickle

def mean_variance(s, cap = 1000, noise_std = 0.5):
    mu_x = 2.0 + np.sum(s)

    def conditional_first_moment(x):
        a = x * x
        u = a / noise_std

        phi_u = stats.norm.pdf(u) #np.exp(-0.5 * u * u) / sqrt_2pi
        Phi_u = stats.norm.cdf(u) #ndtr(u)

        return a * Phi_u + noise_std * phi_u

    def conditional_second_moment(x):
        a = x * x
        u = a / noise_std

        phi_u = stats.norm.pdf(u)
        Phi_u = stats.norm.cdf(u)

        return (a * a + noise_std * noise_std) * Phi_u + a * noise_std * phi_u

    # Integrate against Z ~ N(0, 1), with X = mu_x + sd_x * Z.
    def mean_integrand(z):
        x = mu_x + z
        return conditional_first_moment(x) * stats.norm.pdf(z)

    def second_moment_integrand(z):
        x = mu_x + z
        return conditional_second_moment(x) * stats.norm.pdf(z)

    mean, _ = quad(mean_integrand, -np.inf, np.inf, epsabs=1e-10, 
                   epsrel=1e-10, limit=200)

    second_moment, _ = quad(second_moment_integrand, -np.inf, np.inf, 
                            epsabs=1e-10, epsrel=1e-10, limit=200)

    variance = second_moment - mean**2

    # Remove a possible tiny negative value caused by numerical cancellation.
    variance = max(float(variance), 0.0)

    return float(mean) / cap, variance / cap**2

grid = np.linspace(0, 1, 11)
x, y = np.meshgrid(grid, grid, indexing="ij")
S = np.column_stack((x.ravel(), y.ravel()))

ell_S = 0.1
ell_T = 10

n_reg = 50
n_rec = 3950
n_est = 4 * (n_reg + n_rec)
T = np.arange(n_reg + n_rec + n_est).reshape(-1, 1)
sampler = make_light_sampler(ell_S, ell_T, S, T, b = 2, noise_std = 0.5)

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
    Y = np.maximum(Y, 0) / 1000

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
    
    with open("output/less-extreme-weather/valids.pkl", "wb") as f:
        pickle.dump(valids, f)
    with open("output/less-extreme-weather/widths.pkl", "wb") as f:
        pickle.dump(widths, f)
    with open("output/less-extreme-weather/sqerrs.pkl", "wb") as f:
        pickle.dump(sqerrs, f)
    with open("output/less-extreme-weather/estims.pkl", "wb") as f:
        pickle.dump(estims, f)
    with open("output/less-extreme-weather/lowers.pkl", "wb") as f:
        pickle.dump(lowers, f)
    with open("output/less-extreme-weather/uppers.pkl", "wb") as f:
        pickle.dump(uppers, f)
