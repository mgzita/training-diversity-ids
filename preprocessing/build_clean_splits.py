"""
build_clean_splits.py
=====================
Pre-split global deduplication for Paper 1 revision (R1.4).

Pipeline:
1. Pool train + val benign flows from backup (1.8M + 450K = 2.25M)
2. Deduplicate globally across the combined pool
3. Re-split unique rows 80/20 (stratified by original env order preserved)
4. Save new train_dedup2.npz and val_dedup2.npz to artefacts_v2/dedup2/
5. Copy test files from backup (dedup within test is fine — no benign/attack mixing)
6. Run cross-partition audit to confirm zero overlap

Output directory: artefacts_v2/dedup2/
  train_dedup2.npz  (key: X_train)
  val_dedup2.npz    (key: X_val)
  test_cic17_dedup2.npz  (keys: X, y)
  test_cic18_dedup2.npz  (keys: X, y)
  test_unsw_dedup2.npz   (keys: X, y)
  test_botiot_dedup2.npz (keys: X, y)
"""

import os
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
BACKUP_DIR   = r"C:\MLProject\zero_day_project\artefacts_v2_backup"
ARTEFACT_DIR = r"C:\MLProject\zero_day_project\artefacts_v2"
OUT_DIR      = os.path.join(ARTEFACT_DIR, "dedup2")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_SPLIT  = 0.80
SEED         = 42   # for reproducible shuffle before split

TEST_FILES = [
    ("test_cic17.npz",  "test_cic17_dedup2.npz"),
    ("test_cic18.npz",  "test_cic18_dedup2.npz"),
    ("test_unsw.npz",   "test_unsw_dedup2.npz"),
    ("test_botiot.npz", "test_botiot_dedup2.npz"),
]


# ── Helpers ────────────────────────────────────────────────────────────────────
def to_rows(X):
    X = np.ascontiguousarray(X)
    dt = np.dtype((np.void, X.dtype.itemsize * X.shape[1]))
    return X.view(dt).ravel()


def count_overlap(A, B):
    return int(np.intersect1d(to_rows(A), to_rows(B)).size)


# ── Step 1: Pool + global dedup ────────────────────────────────────────────────
def build_global_dedup():
    print("Loading backup train and val ...")
    X_train_raw = np.load(os.path.join(BACKUP_DIR, "train.npz"))["X_train"].astype(np.float32)
    X_val_raw   = np.load(os.path.join(BACKUP_DIR, "val.npz"))["X_val"].astype(np.float32)
    print(f"  train (backup): {X_train_raw.shape}")
    print(f"  val   (backup): {X_val_raw.shape}")

    # Pool
    X_all = np.concatenate([X_train_raw, X_val_raw], axis=0)
    print(f"\nPooled: {X_all.shape}")

    # Global dedup via pandas (preserves first occurrence order)
    import pandas as pd
    df = pd.DataFrame(X_all)
    df_dedup = df.drop_duplicates()
    X_unique = df_dedup.values.astype(np.float32)
    n_removed = len(X_all) - len(X_unique)
    print(f"After global dedup: {X_unique.shape}  ({n_removed:,} duplicates removed, "
          f"{n_removed/len(X_all)*100:.2f}%)")

    return X_unique


# ── Step 2: 80/20 split ────────────────────────────────────────────────────────
def split_train_val(X_unique):
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(X_unique))
    rng.shuffle(idx)

    n_train = int(len(X_unique) * TRAIN_SPLIT)
    train_idx = idx[:n_train]
    val_idx   = idx[n_train:]

    X_train = X_unique[train_idx]
    X_val   = X_unique[val_idx]
    print(f"\nSplit: train={X_train.shape}, val={X_val.shape} "
          f"({len(X_train)/len(X_unique)*100:.1f}% / {len(X_val)/len(X_unique)*100:.1f}%)")
    return X_train, X_val


# ── Step 3: Save train/val ─────────────────────────────────────────────────────
def save_train_val(X_train, X_val):
    out_train = os.path.join(OUT_DIR, "train_dedup2.npz")
    out_val   = os.path.join(OUT_DIR, "val_dedup2.npz")
    np.savez_compressed(out_train, X_train=X_train)
    np.savez_compressed(out_val,   X_val=X_val)
    print(f"Saved: {out_train}")
    print(f"Saved: {out_val}")


# ── Step 4: Dedup test files independently ─────────────────────────────────────
def dedup_test_files():
    print("\nDeduplicating test files ...")
    for in_name, out_name in TEST_FILES:
        in_path  = os.path.join(BACKUP_DIR, in_name)
        out_path = os.path.join(OUT_DIR, out_name)

        if not os.path.exists(in_path):
            print(f"  WARNING: {in_name} not found, skipping")
            continue

        d = np.load(in_path)
        X = d["X"].astype(np.float32)
        y = d["y"].astype(np.int32)

        import pandas as pd
        df = pd.DataFrame(X)
        df["__y__"] = y
        df_dedup = df.drop_duplicates()
        X_dedup = df_dedup.drop(columns=["__y__"]).values.astype(np.float32)
        y_dedup = df_dedup["__y__"].values.astype(np.int32)

        n_rem = len(X) - len(X_dedup)
        print(f"  {in_name}: {len(X):,} -> {len(X_dedup):,} ({n_rem:,} removed, "
              f"{n_rem/len(X)*100:.2f}%)")
        np.savez_compressed(out_path, X=X_dedup, y=y_dedup)
        print(f"  Saved: {out_path}")


# ── Step 5: Audit ──────────────────────────────────────────────────────────────
def audit(X_train, X_val):
    print("\n── Cross-partition audit ──────────────────────────────")
    n = count_overlap(X_train, X_val)
    print(f"  Train ↔ Val: {n:,} shared  "
          f"({n/len(X_train)*100:.4f}% of train, {n/len(X_val)*100:.4f}% of val)")

    print("\n  Train ↔ Test:")
    for _, out_name in TEST_FILES:
        path = os.path.join(OUT_DIR, out_name)
        if not os.path.exists(path):
            continue
        X_test = np.load(path)["X"].astype(np.float32)
        n = count_overlap(X_train, X_test)
        print(f"    {out_name}: {n:,} shared  "
              f"({n/len(X_train)*100:.4f}% of train, {n/len(X_test)*100:.4f}% of test)")

    print("\n  Val ↔ Test:")
    for _, out_name in TEST_FILES:
        path = os.path.join(OUT_DIR, out_name)
        if not os.path.exists(path):
            continue
        X_test = np.load(path)["X"].astype(np.float32)
        n = count_overlap(X_val, X_test)
        print(f"    {out_name}: {n:,} shared  "
              f"({n/len(X_val)*100:.4f}% of val, {n/len(X_test)*100:.4f}% of test)")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Pre-split global deduplication pipeline")
    print("=" * 60)

    X_unique        = build_global_dedup()
    X_train, X_val  = split_train_val(X_unique)
    save_train_val(X_train, X_val)
    dedup_test_files()
    audit(X_train, X_val)

    print("\nDone. New files in:", OUT_DIR)
    print("Update DATA_DIR in all training scripts to point to dedup2/")


if __name__ == "__main__":
    main()
