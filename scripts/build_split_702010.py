"""
build_split_702010.py
Disjoint 70/10/20 train/val/test split for Paper 1, split within each environment.
 1. Tag benign flows by environment (blocks of the backup train.npz/val.npz: CIC17, CIC18, UNSW).
 2. Global dedup on the 18-feature vector across all pooled benign flows (first occurrence kept).
 3. Shuffle within each environment (seed 42) and split 70/10/20 -> train / val / benign test.
 4. Attack test flows: the existing test files minus any flow whose vector is in the benign pool,
    deduplicated on the vector within and across test files.
 5. Audit: every pair of partitions must overlap in exactly zero feature vectors.
Usage: python build_split_702010.py IN_DIR OUT_DIR
 IN_DIR needs train.npz (X_train), val.npz (X_val), and the attack test files
 test_cic17_dedup2.npz, test_cic18_dedup2.npz, test_unsw_dedup2.npz (with attack_cat), test_botiot_dedup2.npz.
"""
import sys, os, numpy as np
IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
SEED = 42; ENVS = ["cic17", "cic18", "unsw"]

def keys(a):
    a = np.ascontiguousarray(a.astype(np.float32))
    return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()

X = np.load(f"{IN}/train.npz")["X_train"]; V = np.load(f"{IN}/val.npz")["X_val"]
pool, tag = [], []
for i in range(3):
    for A, b in ((X, 600000), (V, 150000)):
        blk = A[i*b:(i+1)*b]; pool.append(blk); tag.append(np.full(len(blk), i))
pool = np.concatenate(pool); tag = np.concatenate(tag)
_, first = np.unique(keys(pool), return_index=True); first.sort()      # first occurrence, original order
pool, tag = pool[first], tag[first]
print("unique benign:", len(pool), {e: int((tag == i).sum()) for i, e in enumerate(ENVS)})

rng = np.random.default_rng(SEED); part = {}
for i, e in enumerate(ENVS):
    idx = np.where(tag == i)[0]; rng.shuffle(idx); n = len(idx)
    a, b = int(n*0.7), int(n*0.8)
    part[e] = {"train": pool[idx[:a]], "val": pool[idx[a:b]], "test": pool[idx[b:]]}
    print(e, {k: len(v) for k, v in part[e].items()})
    for k, v in part[e].items(): np.savez_compressed(f"{OUT}/{k}_benign_{e}.npz", X=v)
np.savez_compressed(f"{OUT}/train_multifull.npz", X_train=np.concatenate([part[e]["train"] for e in ENVS]))
np.savez_compressed(f"{OUT}/val_multi.npz", X_val=np.concatenate([part[e]["val"] for e in ENVS]))

poolset = set(keys(pool).tolist()); seen = set(); att_keys = {}
for name, f in [("cic17","test_cic17_dedup2"),("cic18","test_cic18_dedup2"),("unsw","test_unsw_dedup2"),("botiot","test_botiot_dedup2")]:
    z = np.load(f"{IN}/{f}.npz", allow_pickle=True); m = z["y"] == 1
    Xa = z["X"][m]; cat = z["attack_cat"][m] if "attack_cat" in z.files else None
    kk = keys(Xa).tolist(); keep = np.zeros(len(kk), bool)
    for j, k in enumerate(kk):
        if k not in poolset and k not in seen: keep[j] = True; seen.add(k)
    print(name, "attack", len(kk), "kept", int(keep.sum()), "dropped (in pool/duplicate)", int((~keep).sum()))
    d = {"X": Xa[keep]}
    if cat is not None: d["attack_cat"] = cat[keep]
    np.savez_compressed(f"{OUT}/test_attack_{name}.npz", **d); att_keys[name] = set(keys(Xa[keep]).tolist())
    if name != "botiot":
        Xb = part[name]["test"]; Xt = np.concatenate([Xb, Xa[keep]]); yt = np.r_[np.zeros(len(Xb)), np.ones(int(keep.sum()))].astype(np.int32)
        np.savez_compressed(f"{OUT}/test_{name}_702010.npz", X=Xt.astype(np.float32), y=yt)
        print("  test", name, "benign", len(Xb), "attack", int(keep.sum()), f"attack share {keep.sum()/len(yt):.4f}")
    else:
        np.savez_compressed(f"{OUT}/test_botiot_702010.npz", X=Xa[keep], y=np.ones(int(keep.sum()), np.int32))

# audit
sets = {}
for e in ENVS:
    for k in ("train", "val", "test"): sets[f"{k}_{e}"] = set(keys(part[e][k]).tolist())
for n, s in att_keys.items(): sets[f"attack_{n}"] = s
names = list(sets); bad = 0
for i in range(len(names)):
    for j in range(i+1, len(names)):
        o = len(sets[names[i]] & sets[names[j]])
        if o: bad += 1; print("OVERLAP", names[i], names[j], o)
print("pairs with overlap:", bad, "(expected 0)")
