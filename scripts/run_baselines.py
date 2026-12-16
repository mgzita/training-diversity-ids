"""
run_baselines.py : Isolation Forest + HBOS at full scale (single = CIC17 train, full = Multi-Full),
and IF/HBOS/LOF/OC-SVM at N=10,000 from CIC17 train. Normalization bounds fit on TRAINING scores only.
Output: results/baselines_fullscale.csv, results/baselines_10k.csv
"""
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from common import *

class HBOS:
    def __init__(self, bins=10): self.bins = bins
    def fit(self, X):
        self.h = []
        for j in range(X.shape[1]):
            c, e = np.histogram(X[:, j], bins=self.bins, density=True); self.h.append((np.maximum(c, 1e-10), e))
        return self
    def score(self, X):
        s = np.zeros(len(X))
        for j, (c, e) in enumerate(self.h): s += -np.log(c[np.clip(np.searchsorted(e[1:-1], X[:, j]), 0, len(c)-1)])
        return s

def evaluate(fn, Xtr, tests, name, cond):
    st = fn(Xtr); p1, p99 = float(np.percentile(st, 1)), float(np.percentile(st, 99))
    tau = float(np.percentile(norm(st, p1, p99), 95)); row = {"method": name, "condition": cond, "n_train": len(Xtr)}
    for k, (X, y) in tests.items():
        sc = norm(fn(X), p1, p99)
        if k == "botiot": row["BoT_DR"] = float((sc > tau).mean())
        else: row[f"{k}_AUC"] = float(roc_auc_score(y, sc))
    return row

tests = get_tests(); rows = []
for cond in ["single", "full"]:
    Xtr, _ = get_train_val(cond)
    clf = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1).fit(Xtr)
    rows.append(evaluate(lambda X: -clf.score_samples(X), Xtr, tests, "Isolation Forest", cond))
    h = HBOS().fit(Xtr); rows.append(evaluate(h.score, Xtr, tests, "HBOS", cond))
pd.DataFrame(rows).to_csv(os.path.join(RES, "baselines_fullscale.csv"), index=False)

X10 = sample(get_train_val("single")[0], 10_000, 42); rows = []
clf = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1).fit(X10); rows.append(evaluate(lambda X: -clf.score_samples(X), X10, tests, "Isolation Forest", "10k"))
h = HBOS().fit(X10); rows.append(evaluate(h.score, X10, tests, "HBOS", "10k"))
lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X10); rows.append(evaluate(lambda X: -lof.decision_function(X), X10, tests, "LOF", "10k"))
oc = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale").fit(X10); rows.append(evaluate(lambda X: -oc.decision_function(X), X10, tests, "OC-SVM", "10k"))
pd.DataFrame(rows).to_csv(os.path.join(RES, "baselines_10k.csv"), index=False); print(pd.DataFrame(rows).round(3))
