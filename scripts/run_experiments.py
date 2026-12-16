"""
run_experiments.py MODEL CONDITION     e.g.  python run_experiments.py dae full
 MODEL: ae | dae | svdd         CONDITION: single | matched | full | lodo | lodo-<env> | matched2 | singleunsw
Writes results/<model>_<condition>.csv (checkpointed per seed; safe to restart).
For `dae full` it also writes threshold sweep (all 3 datasets), raw AUC, seed-42 scores, and per-attack table.
"""
import sys, os, numpy as np, pandas as pd
from common import *
from common import _clip, _load, torch

def main(model_name, cond):
    out = os.path.join(RES, f"{model_name}_{cond}.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out); done = set(zip(d["seed"], d.get("fold", pd.Series([""]*len(d)))))
    tests = get_tests()
    is_lodo = cond.startswith("lodo")          # "lodo" = all three folds, "lodo-<env>" = one fold
    folds = [f"lodo-{e}" for e in ENVS] if cond == "lodo" else [cond]
    for seed in SEEDS:
        for fold in folds:
            key = (seed, fold if is_lodo else "")
            if key in done: log.info("skip %s", key); continue
            t0 = time.time(); log.info("=== %s %s seed %d ===", model_name, fold, seed)
            Xtr, Xva = get_train_val(fold); log.info("train %d val %d", len(Xtr), len(Xva))
            model, c = train(model_name, Xtr, Xva, seed)
            p1, p99, vn = calibrate(model, c, Xtr, Xva, seed); tau = float(np.percentile(vn, 95))
            row = {"seed": seed, "condition": cond, "n_train": len(Xtr), "tau": tau}
            if is_lodo: row.update(fold=fold, held_out=fold.split("-")[1])
            sc_all = {}
            for name, (X, y) in tests.items():
                sc = norm(scores(model, c, X), p1, p99); sc_all[name] = sc
                if name == "botiot": row["BoT-IoT_DR"] = float((sc > tau).mean()); continue
                if is_lodo and name != fold.split("-")[1]: continue    # LODO: only the held-out environment
                row[f"{name}_AUC"] = roc_auc_score(y, sc); row[f"{name}_PRAUC"] = average_precision_score(y, sc)
                m = confusion(sc, y, tau); row.update({f"{name}_{k}": v for k, v in m.items()})
                log.info("  %s AUC=%.4f F1=%.4f FPR=%.4f", name, row[f"{name}_AUC"], m["F1"], m["FPR"])
            append_csv(out, [row])
            torch.save({"state": model.state_dict(), "center": c, "p1": p1, "p99": p99, "tau": tau},
                       os.path.join(RES, f"model_{model_name}_{fold}_seed{seed}.pt"))
            if model_name == "dae" and cond == "full":
                th = []
                for name in ENVS:
                    X, y = tests[name]
                    for p in TAU_PERCS:
                        tp_ = float(np.percentile(vn, p)); m = confusion(sc_all[name], y, tp_)
                        th.append(dict(seed=seed, dataset=name, tau_percentile=p, tau=tp_, **m))
                append_csv(os.path.join(RES, "dae_full_threshold.csv"), th)
                raw = {"seed": seed}
                for name in ENVS: raw[f"{name}_rawAUC"] = roc_auc_score(tests[name][1], scores(model, c, tests[name][0]))
                append_csv(os.path.join(RES, "dae_full_raw_auc.csv"), [raw])
                if seed == 42:
                    np.savez_compressed(os.path.join(RES, "dae_full_scores_seed42.npz"),
                        **{f"{n}_norm": sc_all[n] for n in sc_all}, **{f"{n}_labels": tests[n][1] for n in tests})
                    per_attack(model, c, p1, p99, tau)
            log.info("done in %.1f min", (time.time()-t0)/60)
    d = pd.read_csv(out); log.info("SUMMARY %s %s\n%s", model_name, cond,
        d[[x for x in d.columns if x.endswith(("_AUC","_DR","_F1"))]].agg(["mean","std"]).round(4).to_string())

def per_attack(model, c, p1, p99, tau):
    rows = []
    for ds, f in [("UNSW-NB15", "test_attack_unsw.npz"), ("BoT-IoT", "test_attack_botiot.npz")]:
        d = np.load(os.path.join(DATA, f), allow_pickle=True); X = _clip(d["X"]); cat = d["attack_cat"]
        sc = norm(scores(model, c, X), p1, p99)
        for k in np.unique(cat):
            m = cat == k; rows.append(dict(dataset=ds, attack_type=str(k), n_samples=int(m.sum()), DR=float((sc[m] > tau).mean())))
        rows.append(dict(dataset=ds, attack_type="ALL attacks", n_samples=len(sc), DR=float((sc > tau).mean())))
    X, y = tests_benign = get_tests()["unsw"]; sc = norm(scores(model, c, X), p1, p99)
    rows.append(dict(dataset="UNSW-NB15", attack_type="Benign (FPR)", n_samples=int((y==0).sum()), DR=float((sc[y==0] > tau).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "per_attack_seed42.csv"), index=False)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
