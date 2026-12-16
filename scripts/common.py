"""
common.py  (Paper 1, 70/10/20 disjoint split)
Shared data loading, models, training and scoring for every experiment.
Fixes vs the dedup2 scripts:
  * environments come from real per-environment files, not positional thirds of a shuffled array
  * ONE AE class for AE and DAE (DAE only adds input noise in training); same validation (clean) everywhere
  * normalization bounds (p1, p99) fit on a seeded random sample of TRAINING scores, never on test scores
  * tau = p95 of normalized benign validation scores (never test-calibrated)
"""
import os, sys, time, logging
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.environ.get("V3_ROOT", r"C:/MLProject/zero_day_project/artefacts_v3_702010")
DATA = os.path.join(ROOT, "data"); RES = os.path.join(ROOT, "results"); os.makedirs(RES, exist_ok=True)
ENVS = ["cic17", "cic18", "unsw"]
SEEDS = [42, 123, 456, 789, 999]
N_PER_ENV = 164_215                 # Multi-Matched: 3 x 164,215 = 492,645 = Single (CIC17 train)
N_VAL_PER_ENV_MATCHED = N_PER_ENV // 7   # same 70:10 ratio as the full split
BATCH, LR, EPOCHS, PATIENCE, NOISE_STD, WD = 256, 1e-3, 100, 10, 0.1, 1e-6
TAU_PERCS = [90, 92.5, 95, 97.5, 99]
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("v3")

def _clip(a): return np.clip(a, -10, 10).astype(np.float32)
def _load(name, key): return _clip(np.load(os.path.join(DATA, name))[key])

def sample(X, n, seed=42):
    return X[np.random.default_rng(seed).choice(len(X), size=n, replace=False)]

def get_train_val(condition):
    """Return (X_train, X_val). condition: single | matched | full | lodo-<heldout env>"""
    if condition == "single":
        return _load("train_benign_cic17.npz", "X"), _load("val_benign_cic17.npz", "X")
    if condition == "matched":
        tr = np.concatenate([sample(_load(f"train_benign_{e}.npz", "X"), N_PER_ENV, 42) for e in ENVS])
        va = np.concatenate([sample(_load(f"val_benign_{e}.npz", "X"), N_VAL_PER_ENV_MATCHED, 42) for e in ENVS])
        return tr, va
    if condition == "full":
        return _load("train_multifull.npz", "X_train"), _load("val_multi.npz", "X_val")
    if condition == "matched2":      # CIC17 + CIC18 only, same total size as single/matched
        e2 = ["cic17", "cic18"]
        tr = np.concatenate([sample(_load(f"train_benign_{e}.npz", "X"), N_PER_ENV * 3 // 2, 42) for e in e2])
        va = np.concatenate([sample(_load(f"val_benign_{e}.npz", "X"), N_VAL_PER_ENV_MATCHED * 3 // 2, 42) for e in e2])
        return tr, va
    if condition == "singleunsw":    # UNSW only, same total size as single
        # UNSW has only 455,896 train flows (< 492,645), so all of them are used (92% of the Single size)
        return _load("train_benign_unsw.npz", "X"), _load("val_benign_unsw.npz", "X")
    if condition.startswith("lodo-"):
        held = condition.split("-", 1)[1]; keep = [e for e in ENVS if e != held]
        return (np.concatenate([_load(f"train_benign_{e}.npz", "X") for e in keep]),
                np.concatenate([_load(f"val_benign_{e}.npz", "X") for e in keep]))
    raise ValueError(condition)

def get_tests():
    t = {}
    for e in ENVS:
        d = np.load(os.path.join(DATA, f"test_{e}_702010.npz")); t[e] = (_clip(d["X"]), d["y"].astype(int))
    d = np.load(os.path.join(DATA, "test_botiot_702010.npz")); t["botiot"] = (_clip(d["X"]), d["y"].astype(int))
    return t

import torch, torch.nn as nn
class AE(nn.Module):
    def __init__(self, d=18):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d,64), nn.ReLU(), nn.Linear(64,32), nn.ReLU(), nn.Linear(32,16), nn.ReLU(), nn.Linear(16,8))
        self.dec = nn.Sequential(nn.Linear(8,16), nn.ReLU(), nn.Linear(16,32), nn.ReLU(), nn.Linear(32,64), nn.ReLU(), nn.Linear(64,d))
    def forward(self, x): return self.dec(self.enc(x))
class SVDDNet(nn.Module):
    def __init__(self, d=18, z=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d,64,bias=False), nn.ReLU(), nn.Linear(64,32,bias=False), nn.ReLU(), nn.Linear(32,z,bias=False))
    def forward(self, x): return self.net(x)

def train(model_name, X_train, X_val, seed):
    """model_name: ae | dae | svdd. Returns (model, center_or_None)."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xt, Xv = torch.FloatTensor(X_train), torch.FloatTensor(X_val)
    if model_name == "svdd":
        model = SVDDNet(d=Xt.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
        model.eval()
        with torch.no_grad(): c = model(Xt[:10000]).mean(0).detach()
        loss_fn = lambda x: ((model(x) - c) ** 2).mean()
    else:
        model = AE(d=Xt.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=LR); c = None
        crit = nn.HuberLoss(delta=1.0)
        def loss_fn(x, train_mode=False):
            inp = torch.clamp(x + torch.randn_like(x) * NOISE_STD, -10, 10) if (model_name == "dae" and train_mode) else x
            return crit(model(inp), x)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    best, pat, state = float("inf"), 0, None
    for ep in range(EPOCHS):
        model.train(); idx = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            b = Xt[idx[i:i+BATCH]]
            loss = loss_fn(b) if model_name == "svdd" else loss_fn(b, True)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl = (loss_fn(Xv) if model_name == "svdd" else loss_fn(Xv, False)).item()   # clean validation for all
        sched.step(vl)
        if vl < best: best, pat, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= PATIENCE: log.info("  early stop epoch %d", ep + 1); break
    model.load_state_dict(state); return model, c

def scores(model, c, X):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 10000):
            b = torch.FloatTensor(X[i:i+10000])
            out.append((((model(b) - c) ** 2).sum(1) if c is not None else ((model(b) - b) ** 2).mean(1)).numpy())
    return np.concatenate(out)

def norm(s, p1, p99):
    """Affine rescale by training-score percentiles. NOT clipped: clipping to [0,1] makes every test flow
    that scores above the training p99 identical (AUROC = 0.5, p99 threshold = 1.0), which destroyed the
    ranking for out-of-domain test sets in the first v3 run. AUROC/PR-AUC are rank-based, so this is
    equal to the raw-score AUROC; thresholds are unaffected for any tau < 1."""
    return (s - p1) / (p99 - p1 + 1e-8)

def calibrate(model, c, X_train, X_val, seed):
    sub = X_train[np.random.default_rng(seed).choice(len(X_train), size=min(50000, len(X_train)), replace=False)]
    s = scores(model, c, sub); p1, p99 = float(np.percentile(s, 1)), float(np.percentile(s, 99))
    vn = norm(scores(model, c, X_val), p1, p99)
    return p1, p99, vn

def confusion(sc, y, tau):
    p = sc > tau; tp = int((p & (y==1)).sum()); fp = int((p & (y==0)).sum()); fn = int((~p & (y==1)).sum()); tn = int((~p & (y==0)).sum())
    rec = tp/(tp+fn) if tp+fn else float("nan"); fpr = fp/(fp+tn) if fp+tn else float("nan")
    prec = tp/(tp+fp) if tp+fp else 0.0; f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    return dict(Recall=rec, FPR=fpr, Precision=prec, F1=f1)

def append_csv(path, rows):
    old = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    pd.DataFrame(old + rows).to_csv(path, index=False)
