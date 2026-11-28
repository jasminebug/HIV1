"""Cross-validated benchmark: discrimination, calibration, selective prediction."""
from __future__ import annotations
import argparse, json, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.utils import check_random_state

from . import config as C
from . import data as D
from . import evaluate as E
from .models import CalibratedEnsemble

from .paths import ROOT, RESULTS  # noqa: E402


def shuffled_group_folds(groups, y, n_splits, seed):
    """GroupKFold over a randomly relabelled group index (adds repeat variation)."""
    rng = check_random_state(seed)
    uniq = np.unique(groups)
    perm = rng.permutation(len(uniq))
    remap = {g: perm[i] for i, g in enumerate(uniq)}
    gg = np.array([remap[g] for g in groups])
    return GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, gg)


def folds_for(scheme, X, y, groups, n_splits, seed):
    if scheme == "random":
        return StratifiedKFold(n_splits=n_splits, shuffle=True,
                               random_state=seed).split(X, y)
    if scheme == "cluster":
        return shuffled_group_folds(groups, y, n_splits, seed)
    raise ValueError(scheme)


def restrict_features(X, panel, mode):
    """Feature-set ablation."""
    if mode == "all":
        return X
    if mode == "major_drm":
        cols = [c for c in X.columns if D.is_major_drm(c, panel)]
        return X[cols] if cols else X.iloc[:, :1] * 0
    raise ValueError(mode)


def run_drug(panel, drug, df, models, schemes, feature_mode="all",
             n_repeats=C.N_REPEATS, n_folds=C.N_FOLDS, seed=C.RANDOM_STATE,
             collect_predictions=False):
    X_full, y, groups, fold_change, sub = D.build_drug_dataset(panel, drug, df)
    if len(y) < C.MIN_ISOLATES or len(np.unique(y)) < 2:
        return [], None
    X = restrict_features(X_full, panel, feature_mode)
    Xv = X.values.astype(np.float32)
    baseline = D.drm_count_score(X_full, panel)

    rows = []
    stash = {}
    for scheme in schemes:
        for rep in range(n_repeats):
            s = seed + 1000 * rep
            for model_name in models:
                oof = {k: np.full(len(y), np.nan)
                       for k in ("uncalibrated", "platt", "isotonic")}
                for tr, te in folds_for(scheme, Xv, y, groups, n_folds, s):
                    if len(np.unique(y[tr])) < 2:
                        continue
                    est = CalibratedEnsemble(model_name, seed=s).fit(Xv[tr], y[tr])
                    preds = est.predict_all(Xv[te])
                    for k, v in preds.items():
                        oof[k][te] = v
                for cal, p in oof.items():
                    ok = ~np.isnan(p)
                    if ok.sum() < 20 or len(np.unique(y[ok])) < 2:
                        continue
                    m = E.all_metrics(y[ok], p[ok])
                    m.update(panel=panel, drug=drug, model=model_name,
                             calibration=cal, split=scheme, repeat=rep,
                             features=feature_mode, n_features=X.shape[1],
                             cutoff=C.CUTOFFS[drug])
                    rows.append(m)
                if collect_predictions and rep == 0:
                    stash[(scheme, model_name)] = {k: v.copy() for k, v in oof.items()}
            # knowledge baseline (deterministic score, evaluated once per repeat)
            if baseline.std() > 0:
                mb = E.all_metrics(y, baseline / max(baseline.max(), 1))
                mb.update(panel=panel, drug=drug, model="DRM-count",
                          calibration="uncalibrated", split=scheme, repeat=rep,
                          features=feature_mode, n_features=0,
                          cutoff=C.CUTOFFS[drug])
                rows.append(mb)
    meta = {"panel": panel, "drug": drug, "n_isolates": int(len(y)),
            "n_resistant": int(y.sum()), "prevalence": float(y.mean()),
            "n_features": int(X.shape[1]), "n_clusters": int(len(np.unique(groups))),
            "cutoff": C.CUTOFFS[drug], "cutoff_source": C.CUTOFF_SOURCE[drug]}
    if collect_predictions:
        stash["_y"] = y
        stash["_meta"] = meta
    return rows, (meta, stash if collect_predictions else None)


def main():
    ap = argparse.ArgumentParser(description="CARE-HIV benchmark")
    ap.add_argument("--models", default="LR,RF,HGB")
    ap.add_argument("--schemes", default="random,cluster")
    ap.add_argument("--features", default="all")
    ap.add_argument("--repeats", type=int, default=C.N_REPEATS)
    ap.add_argument("--drugs", default="")
    ap.add_argument("--out", default="benchmark")
    args = ap.parse_args()

    models = args.models.split(",")
    schemes = args.schemes.split(",")
    only = set(args.drugs.split(",")) if args.drugs else None

    RESULTS.mkdir(exist_ok=True, parents=True)
    (RESULTS / "predictions").mkdir(exist_ok=True)
    per_drug = RESULTS / f"per_drug_{args.out}"
    per_drug.mkdir(exist_ok=True)
    all_rows, metas = [], []
    t0 = time.time()
    for panel, drugs in C.DRUGS.items():
        df = D.load_panel(panel)
        for drug in drugs:
            if only and drug not in only:
                continue
            t1 = time.time()
            cache = per_drug / f"{panel}_{drug}.csv"
            meta_cache = per_drug / f"{panel}_{drug}_meta.json"
            if cache.exists() and meta_cache.exists():
                all_rows.extend(pd.read_csv(cache).to_dict("records"))
                metas.append(json.loads(meta_cache.read_text()))
                print(f"  {panel:5s} {drug:4s} cached", flush=True)
                continue
            rows, info = run_drug(panel, drug, df, models, schemes,
                                  feature_mode=args.features,
                                  n_repeats=args.repeats,
                                  collect_predictions=(args.features == "all"))
            if not rows:
                print(f"  skip {drug}", flush=True)
                continue
            all_rows.extend(rows)
            meta, stash = info
            metas.append(meta)
            pd.DataFrame(rows).to_csv(cache, index=False)
            meta_cache.write_text(json.dumps(meta))
            if stash:
                arrays = {"y": stash["_y"]}
                for key, d in stash.items():
                    if isinstance(key, tuple):
                        sc, mo = key
                        for cal, v in d.items():
                            arrays[f"{sc}|{mo}|{cal}"] = v
                np.savez_compressed(
                    RESULTS / "predictions" / f"{panel}_{drug}.npz", **arrays)
            print(f"  {panel:5s} {drug:4s} n={meta['n_isolates']:4d} "
                  f"prev={meta['prevalence']:.2f} [{time.time()-t1:.0f}s]", flush=True)
    pd.DataFrame(all_rows).to_csv(RESULTS / f"{args.out}_raw.csv", index=False)
    pd.DataFrame(metas).to_csv(RESULTS / "dataset_summary.csv", index=False)
    print(f"total {time.time()-t0:.0f}s -> results/{args.out}_raw.csv", flush=True)


if __name__ == "__main__":
    main()
