"""Ablations: mutation-mixture handling and knowledge-restricted feature sets."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from . import config as C
from . import data as D
from . import evaluate as E
from .models import CalibratedEnsemble
from .experiment import folds_for

from .paths import ROOT, RESULTS  # noqa: E402


def encode_mixture_variant(df, variant, min_count=C.MIN_FEATURE_COUNT):
    """Alternative encodings of amino-acid mixtures.

    multi_hot  - every amino acid in a mixture is activated (CARE-HIV default)
    first_only - only the first listed amino acid is kept
    drop_mixed - isolates carrying any mixture are removed
    """
    pcols = D.position_columns(df)
    keep = np.ones(len(df), dtype=bool)
    if variant == "drop_mixed":
        for col in pcols:
            n_aa = df[col].astype(object).map(lambda v: len(D.parse_cell(v)))
            keep &= (n_aa.values <= 1)
    sub = df.loc[keep].reset_index(drop=True)
    records, n = {}, len(sub)
    for col in pcols:
        pos = int(col[1:])
        parsed = [D.parse_cell(v) for v in sub[col].astype(object).values]
        if variant == "first_only":
            parsed = [lst[:1] for lst in parsed]
        for aa in sorted({a for lst in parsed for a in lst}):
            vec = np.fromiter((1 if aa in lst else 0 for lst in parsed),
                              dtype=np.int8, count=n)
            if vec.sum() >= min_count:
                records[f"{pos}{aa}"] = vec
    X = pd.DataFrame(records, index=sub.index)
    X = X[sorted(X.columns, key=lambda f: (int(f[:-1]), f[-1]))]
    return X, sub, keep


def evaluate_variant(panel, drug, df, variant, model="HGB",
                     n_repeats=3, n_folds=C.N_FOLDS, seed=C.RANDOM_STATE):
    X, sub, keep = encode_mixture_variant(df, variant)
    mask = sub[drug].notna().values
    X = X.loc[mask].reset_index(drop=True)
    y = (sub.loc[mask, drug].astype(float).values > C.CUTOFFS[drug]).astype(int)
    if len(y) < C.MIN_ISOLATES or len(np.unique(y)) < 2 or X.shape[1] == 0:
        return []
    Xv = X.values.astype(np.float32)
    rows = []
    for rep in range(n_repeats):
        s = seed + 1000 * rep
        p = np.full(len(y), np.nan)
        for tr, te in StratifiedKFold(n_folds, shuffle=True,
                                      random_state=s).split(Xv, y):
            est = CalibratedEnsemble(model, seed=s).fit(Xv[tr], y[tr])
            p[te] = est.predict_all(Xv[te])["isotonic"]
        m = E.all_metrics(y, p)
        m.update(panel=panel, drug=drug, variant=variant, model=model,
                 repeat=rep, n_features=X.shape[1], n_isolates=len(y),
                 n_dropped=int((~keep).sum()))
        rows.append(m)
    return rows


def main():
    ap = argparse.ArgumentParser(description="CARE-HIV ablations")
    ap.add_argument("--variants", default="multi_hot,first_only,drop_mixed")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="ablation_mixtures")
    args = ap.parse_args()
    cache_dir = RESULTS / f"per_drug_{args.out}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for panel, drugs in C.DRUGS.items():
        df = D.load_panel(panel)
        for drug in drugs:
            for variant in args.variants.split(","):
                cache = cache_dir / f"{panel}_{drug}_{variant}.csv"
                if cache.exists():
                    rows.extend(pd.read_csv(cache).to_dict("records"))
                    continue
                r = evaluate_variant(panel, drug, df, variant,
                                     n_repeats=args.repeats)
                if r:
                    pd.DataFrame(r).to_csv(cache, index=False)
                rows.extend(r)
                if r:
                    print(f"  {panel:5s} {drug:4s} {variant:10s} "
                          f"AUROC={np.mean([x['auroc'] for x in r]):.4f} "
                          f"n={r[0]['n']}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"{args.out}.csv", index=False)
    print("written", flush=True)


if __name__ == "__main__":
    main()
