"""Mutation-level attribution and quantitative concordance with HIVDB knowledge."""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from . import config as C
from . import data as D
from .models import make_model

from .paths import ROOT, RESULTS  # noqa: E402


def shap_attributions(model, X: np.ndarray, background: np.ndarray):
    """Mean absolute SHAP value per feature for a tree ensemble."""
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                      # (n, features, classes)
        sv = sv[:, :, -1]
    return sv


def signed_importance(sv: np.ndarray, X: np.ndarray):
    """Mean SHAP value among isolates that actually carry the mutation.

    This gives the direction and magnitude of each mutation's contribution to
    the predicted probability of reduced susceptibility.
    """
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        carriers = X[:, j] > 0
        if carriers.any():
            out[j] = sv[carriers, j].mean()
    return out


def concordance_metrics(ranked_features, panel, k_values=(5, 10, 20)):
    """How well the model's ranking recovers HIVDB major resistance mutations."""
    flags = np.array([D.is_major_drm(f, panel) for f in ranked_features], dtype=int)
    total_major = int(flags.sum())
    res = {"n_features": len(flags), "n_major_in_feature_set": total_major}
    for k in k_values:
        top = flags[:k]
        res[f"precision_at_{k}"] = float(top.mean()) if k <= len(flags) else np.nan
        res[f"recall_at_{k}"] = float(top.sum() / total_major) if total_major else np.nan
        base = total_major / len(flags) if len(flags) else np.nan
        res[f"enrichment_at_{k}"] = float(top.mean() / base) if base else np.nan
    # rank-based summary: mean normalised rank of major DRMs (0 = best)
    ranks = np.where(flags == 1)[0]
    res["mean_normalised_rank_major"] = (
        float((ranks / max(len(flags) - 1, 1)).mean()) if len(ranks) else np.nan)
    return res


def run_panel(panel, drugs, n_folds=5, seed=C.RANDOM_STATE):
    df = D.load_panel(panel)
    rows, conc = [], []
    for drug in drugs:
        X, y, groups, fold, sub = D.build_drug_dataset(panel, drug, df)
        if len(y) < C.MIN_ISOLATES or len(np.unique(y)) < 2:
            continue
        Xv = X.values.astype(np.float32)
        agg_abs = np.zeros(Xv.shape[1])
        agg_signed = np.zeros(Xv.shape[1])
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        for tr, te in skf.split(Xv, y):
            m = make_model("HGB", seed)
            m.fit(Xv[tr], y[tr])
            sv = shap_attributions(m, Xv[te], Xv[tr])
            agg_abs += np.abs(sv).mean(axis=0) / n_folds
            agg_signed += signed_importance(sv, Xv[te]) / n_folds
        order = np.argsort(-agg_abs)
        ranked = [X.columns[i] for i in order]
        for rank, i in enumerate(order, start=1):
            rows.append({"panel": panel, "drug": drug, "rank": rank,
                         "mutation": X.columns[i],
                         "position": D.feature_position(X.columns[i]),
                         "mean_abs_shap": float(agg_abs[i]),
                         "mean_signed_shap": float(agg_signed[i]),
                         "prevalence": float(Xv[:, i].mean()),
                         "is_major_drm": bool(D.is_major_drm(X.columns[i], panel))})
        c = concordance_metrics(ranked, panel)
        c.update(panel=panel, drug=drug)
        conc.append(c)
        print(f"  {panel:5s} {drug:4s} top5={ranked[:5]}", flush=True)
    return rows, conc


def main():
    ap = argparse.ArgumentParser(description="CARE-HIV explainability analysis")
    ap.add_argument("--out", default="explanations")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True, parents=True)
    rows, conc = [], []
    for panel, drugs in C.DRUGS.items():
        r, c = run_panel(panel, drugs)
        rows.extend(r); conc.extend(c)
    pd.DataFrame(rows).to_csv(RESULTS / f"{args.out}_attributions.csv", index=False)
    pd.DataFrame(conc).to_csv(RESULTS / f"{args.out}_concordance.csv", index=False)
    print("written", flush=True)


if __name__ == "__main__":
    main()
