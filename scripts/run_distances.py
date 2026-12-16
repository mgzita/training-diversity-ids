"""run_distances.py : pairwise MMD (RFF, median bandwidth) and sliced Wasserstein-1 between the three REAL environments (train_benign_<env>)."""
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler
from common import *
from common import _clip, _load
N, NP = 5000, 200
def mmd(X, Y, rng):
    Z = StandardScaler().fit_transform(np.concatenate([X, Y])); Xs, Ys = Z[:len(X)], Z[len(X):]
    sub = Xs[rng.choice(len(Xs), 300, replace=False)]; sq = ((sub[:, None] - sub[None]) ** 2).sum(-1)
    sigma = float(np.sqrt(np.median(sq[sq > 0]) / 2)); D = 1000
    om = rng.normal(0, 1/sigma, (Z.shape[1], D)); b = rng.uniform(0, 2*np.pi, D)
    phi = lambda A: np.sqrt(2/D) * np.cos(A @ om + b)
    return float(np.sqrt(max(np.sum((phi(Xs).mean(0) - phi(Ys).mean(0)) ** 2), 0)))
def sw(X, Y, rng):
    V = rng.standard_normal((NP, X.shape[1])); V /= np.linalg.norm(V, axis=1, keepdims=True)
    return float(np.mean([wasserstein_distance(X @ v, Y @ v) for v in V]))
rng = np.random.default_rng(42)
S = {e: sample(_load(f"train_benign_{e}.npz", "X"), N, 42) for e in ENVS}
M = np.zeros((3, 3)); W = np.zeros((3, 3))
for i in range(3):
    for j in range(i+1, 3):
        M[i, j] = M[j, i] = mmd(S[ENVS[i]], S[ENVS[j]], rng); W[i, j] = W[j, i] = sw(S[ENVS[i]], S[ENVS[j]], rng)
pd.DataFrame(M, index=ENVS, columns=ENVS).to_csv(os.path.join(RES, "mmd_distances.csv"))
pd.DataFrame(W, index=ENVS, columns=ENVS).to_csv(os.path.join(RES, "wasserstein_distances.csv"))
print(pd.DataFrame(M, index=ENVS, columns=ENVS).round(4)); print(pd.DataFrame(W, index=ENVS, columns=ENVS).round(4))
