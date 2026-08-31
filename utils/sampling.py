from sklearn.gaussian_process.kernels import RBF
from scipy import linalg
import numpy as np

def make_gp_sampler(ell_S, ell_T, s, t):
    # ell_S: spatial RBF length scale (scalar or vector, depending on the
    #        spatial dimension and whether anisotropy is desired).
    # ell_T: temporal RBF length scale.
    # s: array of spatial locations, shape (n_S, d).
    # t: array of time points, shape (n_T, 1) or (n_T,).
    #
    # Returns a function that samples from a zero-mean spatiotemporal
    # Gaussian process at s and t with separable covariance kernel
    #
    #     k((s, t), (s', t')) = k_S(s, s') k_T(t, t'),
    #
    # where k_S and k_T are RBF kernels in space and time.

    # Compute covariance matrices
    K_S = RBF(length_scale = ell_S)(s)
    K_T = RBF(length_scale = ell_T)(t)

    # Add jitter for numerical stability
    K_S += 1e-10 * np.eye(K_S.shape[0])
    K_T += 1e-10 * np.eye(K_T.shape[0])

    # Take Cholesky decompositions
    L_S = linalg.cholesky(K_S, lower=True)
    L_T = linalg.cholesky(K_T, lower=True)
    
    def gp_sampler(rng = np.random.default_rng()):
        # Returns:
        #     G, an array of shape (n_T, n_S), where
        #     G[i, j] is the sampled GP value at time t[i]
        #     and spatial location s[j]. 

        # Sample from the Gaussian process
        Z = rng.standard_normal((s.shape[0], t.shape[0]))
        G = (L_S @ Z @ L_T.T).T
        return G
        
    return gp_sampler

def make_light_sampler(ell_S, ell_T, s, t, b = 2, noise_std = 0.5):
    sampler = make_gp_sampler(ell_S, ell_T, s, t)

    def light_sampler(seed = None):
        root_rng = np.random.default_rng(seed)
        gp_rng, noise_rng = root_rng.spawn(2)
        
        G = sampler(gp_rng)
        X = s[:, 0] + s[:, 1] + b + G
        Y = X**2 + noise_rng.normal(scale = noise_std, size = X.shape)
        
        return X, Y

    return light_sampler 

def make_heavy_sampler(ell_S, ell_T, s, t, b = 2, noise_std = 1):
    sampler = make_gp_sampler(ell_S, ell_T, s, t)

    def heavy_sampler(seed = None):
        root_rng = np.random.default_rng(seed)
        gp_rng, noise_rng = root_rng.spawn(2)
        
        G = sampler(gp_rng)
        X = s[:, 0] + s[:, 1] + b + np.exp(G)
        Y = X**2 + noise_rng.normal(scale = noise_std, size = X.shape)
        
        return X, Y

    return heavy_sampler 