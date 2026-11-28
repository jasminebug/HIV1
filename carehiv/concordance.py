"""Explanation concordance against two independent knowledge references."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

from . import config as C
from . import data as D

from .paths import RESULTS  # noqa: E402
K_VALUES = (5, 10, 20)


def reference_flags(features, panel, reference):
    if reference == "major_drm":
        return np.array([D.is_major_drm(f, panel) for f in features], dtype=int)
    if reference == "sdrm":
        return np.array([f in C.SDRM[panel] for f in features], dtype=int)
    raise ValueError(reference)


def metrics_for(features, panel, reference):
    flags = reference_flags(features, panel, reference)
    total = int(flags.sum())
    base = total / len(flags) if len(flags) else np.nan
    out = {"reference": reference, "n_features": len(flags),
           "n_reference_in_features": total}
    for k in K_VALUES:
        top = flags[:k]
        out[f"precision_at_{k}"] = float(top.mean())
        out[f"recall_at_{k}"] = float(top.sum() / total) if total else np.nan
        out[f"enrichment_at_{k}"] = float(top.mean() / base) if base else np.nan
    ranks = np.where(flags == 1)[0]
    out["mean_normalised_rank"] = (float((ranks / max(len(flags) - 1, 1)).mean())
                                   if len(ranks) else np.nan)
    # rank-biased: AUC of the hit curve (probability a reference mutation
    # outranks a non-reference one)
    if 0 < total < len(flags):
        pos = np.where(flags == 1)[0]
        neg = np.where(flags == 0)[0]
        out["rank_auc"] = float((pos[:, None] < neg[None, :]).mean())
    else:
        out["rank_auc"] = np.nan
    return out


def main():
    attr = pd.read_csv(RESULTS / "explanations_attributions.csv")
    rows = []
    for (panel, drug), g in attr.groupby(["panel", "drug"]):
        g = g.sort_values("rank")
        feats = g["mutation"].astype(str).tolist()
        for ref in ("major_drm", "sdrm"):
            m = metrics_for(feats, panel, ref)
            m.update(panel=panel, drug=drug)
            rows.append(m)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "explanations_concordance.csv", index=False)
    print(out.groupby(["reference", "panel"])[
        ["precision_at_5", "precision_at_10", "recall_at_20",
         "enrichment_at_10", "rank_auc"]].mean().round(3).to_string())
    print("\nOVERALL")
    print(out.groupby("reference")[
        ["precision_at_5", "precision_at_10", "recall_at_20",
         "enrichment_at_10", "rank_auc"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
