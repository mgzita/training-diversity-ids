"""
rescale_foldwise.py  -- rebuild the 70/10/20 arrays with SOURCE-ONLY IQR scalers (Paper 1 revision, R2 concern).

Problem: the existing arrays were scaled with ONE IQR scaler fitted on benign data of all three environments
(run_preprocessing_v2.py), so held-out / unseen environments contributed to feature scaling.
Fix: for every experiment, fit the IQR scaler on the benign TRAIN partitions of the SOURCE environments only,
then scale source and target data with it.  The partitions (which row is train/val/test) are NOT changed.

Run from the project root (C:/MLProject/zero_day_project), where run_preprocessing_v2.py and the
preprocessing / preprocessing_v2 packages live:
    python rescale_foldwise.py ARTEFACT_V2_DIR V3_DATA_DIR OUT_DIR
      ARTEFACT_V2_DIR  e.g. artefacts_v2                         (train.npz, val.npz, test_*.npz from run_preprocessing_v2)
      V3_DATA_DIR      e.g. artefacts_v3_702010/data              (the current 70/10/20 files)
      OUT_DIR          e.g. artefacts_v3_foldscale                (written: raw/, <set>/data/, scaler_report.csv)

Stage 1  re-runs steps 1-4 of run_preprocessing_v2 (same RNG, same rows) to recover the UNSCALED features, and checks that
         scaling them with the pooled scaler reproduces artefacts_v2/train.npz and val.npz exactly.  If this check fails the
         script stops: the raw rows are not the ones behind your results.
Stage 2  rebuilds the benign 70/10/20 partitions from the raw rows with row identities carried through dedup and the seeded shuffle (asserted
         equal to the existing files); attack rows are looked up among raw ATTACK rows of the same dataset and the ambiguity count is reported.
Stage 3  for each scaler set, fits IQRScaler on the source train partitions and writes OUT_DIR/<set>/data/ with the same file names.
"""
import sys, os, glob, numpy as np, pandas as pd

def hash_rows(a):
    a = np.ascontiguousarray(np.asarray(a, np.float32) + np.float32(0.0))     # +0.0 turns -0.0 into 0.0
    return pd.util.hash_pandas_object(pd.DataFrame(a), index=False).values

class Lookup:
    """Maps scaled ATTACK rows back to unscaled rows (first occurrence wins) and counts ambiguous matches."""
    def __init__(self): self.S, self.R = [], []
    def add(self, S, R): self.S.append(np.asarray(S, np.float32)); self.R.append(np.asarray(R, np.float32))
    def build(self):
        self.S = np.concatenate(self.S); self.R = np.concatenate(self.R)
        h = hash_rows(self.S); hr = hash_rows(self.R)
        df = pd.DataFrame({"h": h, "hr": hr, "i": np.arange(len(h))})
        self.idx = df.drop_duplicates("h").set_index("h")["i"]
        g = df.groupby("h")["hr"].nunique(); self.ambig = set(g[g > 1].index)
    def to_raw(self, P):
        P = np.asarray(P, np.float32); h = hash_rows(P); pos = self.idx.reindex(h).values
        miss = int(np.isnan(pos).sum())
        if miss: raise RuntimeError(f"{miss} of {len(P)} rows not found among the recovered raw rows")
        pos = pos.astype(np.int64)
        if not np.array_equal(self.S[pos], P): raise RuntimeError("hash collision or mismatch: scaled rows differ")
        self.last_ambiguous = int(np.isin(h, list(self.ambig)).sum()) if self.ambig else 0
        return self.R[pos]

def scale(scaler, X): return np.clip(scaler.transform(X), -10, 10).astype(np.float32)

SETS = {   # set name -> (source environments, experiments to run with it)
    "src_cic18_unsw":  (["cic18", "unsw"],  "lodo-cic17"),
    "src_cic17_unsw":  (["cic17", "unsw"],  "lodo-cic18"),
    "src_cic17_cic18": (["cic17", "cic18"], "lodo-unsw, matched2"),
    "src_cic17":       (["cic17"],          "single"),
    "src_unsw":        (["unsw"],           "singleunsw"),
}

def stage12(art, v3, raw_dir):
    """Recreate preprocessing + 70/10/20 split with raw rows carried alongside the pooled-scaled rows."""
    import run_preprocessing_v2 as rp, json
    from preprocessing.scaler import IQRScaler
    from preprocessing_v2.config import (DATASET_PATHS, CIC2018_RENAME, MAX_TRAIN_ROWS_PER_DS, MAX_VAL_ROWS_PER_DS,
                                         MAX_BOTIOT_ROWS, CORRELATION_THRESHOLD, TRAIN_RATIO)
    os.makedirs(raw_dir, exist_ok=True)
    RNG = rp.RNG; mb = MAX_TRAIN_ROWS_PER_DS + MAX_VAL_ROWS_PER_DS
    d17 = rp.load_benign_cic(DATASET_PATHS["cic2017"], rename=None, max_rows=mb)
    d18 = rp.load_benign_cic(DATASET_PATHS["cic2018"], rename=CIC2018_RENAME, max_rows=mb)
    dsw = rp.load_benign_unsw(max_rows=mb)
    nc = lambda df: set(df.select_dtypes(include=[np.number]).columns) - {"label"}
    common = sorted(nc(d17) & nc(d18) & nc(dsw))
    n_sel = min(50_000, len(d17)); idx = RNG.choice(len(d17), size=n_sel, replace=False)
    selected = rp.spearman_selection(d17.iloc[idx][common].values.astype(np.float32), common, CORRELATION_THRESHOLD)
    ref = list(pd.read_csv(os.path.join(art, "selected_features.csv")).iloc[:, 0])
    assert selected == ref, "feature selection differs from artefacts_v2/selected_features.csv"
    sel_idx = [common.index(f) for f in selected]
    def split(df):
        X = df[common].values.astype(np.float32); ix = np.arange(len(X)); RNG.shuffle(ix); n = int(len(ix) * TRAIN_RATIO)
        return X[ix[:n]], X[ix[n:]]
    (t17, v17), (t18, v18), (tsw, vsw) = split(d17), split(d18), split(dsw)
    Xtr, Xva = np.concatenate([t17, t18, tsw]), np.concatenate([v17, v18, vsw])     # ALL common features, unscaled
    pooled = IQRScaler(); pooled.fit(Xtr[:, sel_idx])
    St, Sv = scale(pooled, Xtr[:, sel_idx]), scale(pooled, Xva[:, sel_idx])
    for name, S, key in (("train.npz", St, "X_train"), ("val.npz", Sv, "X_val")):
        d = np.abs(S - np.load(os.path.join(art, name))[key]).max()
        print(f"check {name}: max |difference| = {d:.3g}"); assert d < 1e-4, "raw rows do not reproduce the existing arrays"
    # ---- replicate build_split_702010.py on scaled AND raw rows in parallel (same pool order, same first-occurrence dedup, same shuffles)
    ENVS = ["cic17", "cic18", "unsw"]; pS, pR, tag = [], [], []
    for i in range(3):
        for A, B, b in ((St, Xtr, MAX_TRAIN_ROWS_PER_DS), (Sv, Xva, MAX_VAL_ROWS_PER_DS)):
            pS.append(A[i*b:(i+1)*b]); pR.append(B[i*b:(i+1)*b]); tag.append(np.full(b, i))
    pS, pR, tag = np.concatenate(pS), np.concatenate(pR), np.concatenate(tag)
    _, first = np.unique(np.ascontiguousarray(pS).view(np.dtype((np.void, pS.dtype.itemsize * pS.shape[1]))).ravel(), return_index=True)
    first.sort(); pS, pR, tag = pS[first], pR[first], tag[first]
    rng = np.random.default_rng(42); part = {}
    for i, e in enumerate(ENVS):
        ix = np.where(tag == i)[0]; rng.shuffle(ix); n = len(ix); a, b = int(n*0.7), int(n*0.8)
        part[e] = {"train": ix[:a], "val": ix[a:b], "test": ix[b:]}
    def save(name, **kw): np.savez_compressed(os.path.join(raw_dir, name), **kw)
    for e in ENVS:
        for k in ("train", "val", "test"):
            ref_arr = np.load(os.path.join(v3, f"{k}_benign_{e}.npz"))["X"]
            assert np.array_equal(pS[part[e][k]], ref_arr), f"{k}_benign_{e}: rebuilt partition differs from the existing file"
            save(f"{k}_benign_{e}.npz", X=pR[part[e][k]])
    save("train_multifull.npz", X_train=np.concatenate([pR[part[e]["train"]] for e in ENVS]))
    save("val_multi.npz", X_val=np.concatenate([pR[part[e]["val"]] for e in ENVS]))
    print("benign partitions rebuilt with row identities and match the existing files exactly")
    # ---- attack / test files: raw attack candidates per dataset, looked up by scaled vector (first occurrence = what dedup kept)
    def cand(df):
        for f in common:
            if f not in df.columns: df[f] = 0.0
        X = df[common].values.astype(np.float32); m = df["label"].values == 1
        L = Lookup(); L.add(scale(pooled, X[m][:, sel_idx]), X[m]); L.build(); return L
    LK = {"cic17": cand(rp.load_all_cic(DATASET_PATHS["cic2017"], max_rows=500_000)),
          "cic18": cand(rp.load_all_cic(DATASET_PATHS["cic2018"], rename=CIC2018_RENAME, max_rows=500_000)),
          "unsw": cand(rp.load_all_unsw(max_rows=500_000)), "botiot": cand(rp.load_botiot(max_rows=MAX_BOTIOT_ROWS))}
    report = {}
    def attack_raw(env, S):
        R = LK[env].to_raw(S); report[env] = report.get(env, 0) + LK[env].last_ambiguous; return R
    for env in ENVS + ["botiot"]:
        z = np.load(os.path.join(v3, f"test_attack_{env}.npz"), allow_pickle=True)
        save(f"test_attack_{env}.npz", **{**{k: z[k] for k in z.files}, "X": attack_raw(env, z["X"])})
    for env in ENVS:
        z = np.load(os.path.join(v3, f"test_{env}_702010.npz")); nb = len(part[env]["test"]); S = z["X"]
        assert np.array_equal(S[:nb], pS[part[env]["test"]]), f"test_{env}_702010 benign block differs from the test partition"
        y = z["y"]; assert (y[:nb] == 0).all() and (y[nb:] == 1).all()
        Ra = np.load(os.path.join(raw_dir, f"test_attack_{env}.npz"), allow_pickle=True)["X"]
        assert np.array_equal(scale(pooled, Ra[:, sel_idx]), S[nb:]), f"test_{env}_702010 attack block differs from test_attack_{env}"
        save(f"test_{env}_702010.npz", X=np.concatenate([pR[part[env]["test"]], Ra]), y=y)
    z = np.load(os.path.join(v3, "test_botiot_702010.npz")); Rb = np.load(os.path.join(raw_dir, "test_attack_botiot.npz"), allow_pickle=True)["X"]
    assert np.array_equal(scale(pooled, Rb[:, sel_idx]), z["X"]); save("test_botiot_702010.npz", X=Rb, y=z["y"])
    json.dump({"common": common, "selected": selected, "sel_idx": sel_idx}, open(os.path.join(raw_dir, "features.json"), "w"))
    json.dump({"attack_rows_in_ambiguous_clipped_groups": report}, open(os.path.join(os.path.dirname(raw_dir), "ambiguity_report.json"), "w"), indent=2)
    print("attack rows whose clipped vector matches >1 distinct raw row (first kept):", report)

def stage3(raw_dir, out_dir):
    import json
    from preprocessing.scaler import IQRScaler
    import run_preprocessing_v2 as rp
    from preprocessing_v2.config import CORRELATION_THRESHOLD
    F = json.load(open(os.path.join(raw_dir, "features.json"))); common = F["common"]; rows = []; manifest = {}
    for name, (src, use) in SETS.items():
        Xs_full = np.concatenate([np.load(os.path.join(raw_dir, f"train_benign_{e}.npz"))["X"] for e in src])
        if "cic17" in src:      # original selection used CIC17 benign data, which is a source environment here
            idx, how = F["sel_idx"], "original selection (50,000 CIC17 benign flows; CIC17 is a source environment)"
        else:                   # CIC17 is NOT a source here: select features from source benign training data only
            smp = Xs_full[np.random.default_rng(42).choice(len(Xs_full), size=min(50_000, len(Xs_full)), replace=False)]
            sel = rp.spearman_selection(smp, common, CORRELATION_THRESHOLD); idx = [common.index(f) for f in sel]
            how = "re-selected (Spearman, 50,000 flows) from source benign training data only"
        sc = IQRScaler(); sc.fit(Xs_full[:, idx]); dd = os.path.join(out_dir, name, "data"); os.makedirs(dd, exist_ok=True)
        sc.save(os.path.join(out_dir, name, "iqr_scaler.npz"))
        manifest[name] = dict(source_envs=src, run_with=use, fit_rows=int(len(Xs_full)), n_features=len(idx), features=[common[i] for i in idx],
                              feature_selection=how, fit_on="benign train partitions of the source environments only", clip=[-10, 10], seeds_for_split=42)
        for f in sorted(glob.glob(os.path.join(raw_dir, "*.npz"))):
            z = np.load(f, allow_pickle=True)
            out = {k: (scale(sc, z[k][:, idx]) if k in ("X", "X_train", "X_val") else z[k]) for k in z.files}
            np.savez_compressed(os.path.join(dd, os.path.basename(f)), **out)
        for e in ["cic17", "cic18", "unsw"]:
            for part in ("train", "test"):
                a = np.load(os.path.join(dd, f"{part}_benign_{e}.npz"))["X"]
                rows.append(dict(scaler_set=name, run_with=use, environment=e, partition=part, source=e in src, n_features=len(idx),
                                 pct_values_at_clip_boundary=100 * float((np.abs(a) >= 10).mean()), mean_abs=float(np.abs(a).mean())))
        print("wrote", dd, "features:", len(idx), "|", how)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "scaler_report.csv"), index=False)
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=2)

if __name__ == "__main__":
    art, v3, out = sys.argv[1:4]; sys.path.insert(0, os.getcwd()); raw_dir = os.path.join(out, "raw")
    if not os.path.exists(os.path.join(raw_dir, "features.json")): stage12(art, v3, raw_dir)
    stage3(raw_dir, out)
