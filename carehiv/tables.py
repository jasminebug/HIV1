"""Paper tables, written as CSV and as a machine-checkable JSON of key numbers."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from pathlib import Path

from . import config as C

from .paths import RESULTS  # noqa: E402
TABLES = RESULTS / "tables"
PRIMARY_MODEL, PRIMARY_CAL, PRIMARY_SPLIT = "LR", "isotonic", "cluster"
PANEL_ORDER = {"PI": 0, "NRTI": 1, "NNRTI": 2}


def ms(series, dp=3):
    return f"{series.mean():.{dp}f} ± {series.std(ddof=0):.{dp}f}"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    bench = pd.read_csv(RESULTS / "benchmark_raw.csv")
    summ = pd.read_csv(RESULTS / "dataset_summary.csv")
    feat = pd.read_csv(RESULTS / "ablation_features_raw.csv")
    mix = pd.read_csv(RESULTS / "ablation_mixtures.csv")
    conc = pd.read_csv(RESULTS / "explanations_concordance.csv")
    key = {}

    # ---- Table 1: dataset
    t1 = summ.copy()
    t1["order"] = t1.panel.map(PANEL_ORDER)
    t1 = t1.sort_values(["order", "drug"]).drop(columns="order")
    t1["drug_name"] = t1.drug.map(C.DRUG_NAMES)
    t1["resistant_pct"] = (t1.prevalence * 100).round(1)
    t1 = t1[["panel", "drug", "drug_name", "n_isolates", "n_resistant",
             "resistant_pct", "cutoff", "cutoff_source", "n_features", "n_clusters"]]
    t1.to_csv(TABLES / "table1_datasets.csv", index=False)
    key["total_isolate_drug_pairs"] = int(t1.n_isolates.sum())
    key["n_drugs"] = int(len(t1))
    key["median_features"] = float(t1.n_features.median())

    # ---- Table 2: per-drug primary results
    sel = bench[(bench.model == PRIMARY_MODEL) & (bench.calibration == PRIMARY_CAL)
                & (bench.split == PRIMARY_SPLIT)]
    t2 = (sel.groupby(["panel", "drug"])
          .agg(AUROC=("auroc", "mean"), AUROC_sd=("auroc", "std"),
               AUPRC=("auprc", "mean"), BalAcc=("balanced_accuracy", "mean"),
               MCC=("mcc", "mean"), Brier=("brier", "mean"), ECE=("ece", "mean"),
               AURC=("aurc", "mean"),
               Cov_at_5pct=("coverage_at_err5", "mean")).reset_index())
    t2["order"] = t2.panel.map(PANEL_ORDER)
    t2 = t2.sort_values(["order", "drug"]).drop(columns="order").round(4)
    t2.to_csv(TABLES / "table2_per_drug.csv", index=False)
    key["per_drug_auroc_mean"] = round(float(t2.AUROC.mean()), 4)
    key["per_drug_auroc_min"] = round(float(t2.AUROC.min()), 4)
    key["per_drug_auroc_max"] = round(float(t2.AUROC.max()), 4)
    key["per_drug_auroc_min_drug"] = str(t2.loc[t2.AUROC.idxmin(), "drug"])
    key["per_drug_auroc_max_drug"] = str(t2.loc[t2.AUROC.idxmax(), "drug"])
    key["n_drugs_auroc_above_090"] = int((t2.AUROC >= 0.90).sum())

    # ---- Table 3: model x calibration x split
    rows = []
    for (split, model, cal), g in bench.groupby(["split", "model", "calibration"]):
        rows.append({"split": split, "model": model, "calibration": cal,
                     "AUROC": ms(g.auroc), "AUPRC": ms(g.auprc),
                     "BalancedAcc": ms(g.balanced_accuracy),
                     "Brier": ms(g.brier), "ECE": ms(g.ece),
                     "AURC": ms(g.aurc, 4),
                     "Coverage_at_5pct_error": ms(g.coverage_at_err5)})
    t3 = pd.DataFrame(rows)
    t3.to_csv(TABLES / "table3_models.csv", index=False)

    def mean_of(df, **f):
        m = np.ones(len(df), bool)
        for k, v in f.items():
            m &= (df[k] == v).values
        return df.loc[m]

    for model in ("LR", "RF", "HGB"):
        for cal in ("uncalibrated", "platt", "isotonic"):
            g = mean_of(bench, split=PRIMARY_SPLIT, model=model, calibration=cal)
            key[f"{model}_{cal}_auroc"] = round(float(g.auroc.mean()), 4)
            key[f"{model}_{cal}_ece"] = round(float(g.ece.mean()), 4)
            key[f"{model}_{cal}_brier"] = round(float(g.brier.mean()), 4)
            key[f"{model}_{cal}_cov5"] = round(float(g.coverage_at_err5.mean()), 4)
    gb = mean_of(bench, split=PRIMARY_SPLIT, model="DRM-count")
    key["baseline_auroc"] = round(float(gb.auroc.mean()), 4)
    key["baseline_ece"] = round(float(gb.ece.mean()), 4)
    key["baseline_cov5"] = round(float(gb.coverage_at_err5.mean()), 4)
    key["baseline_balacc"] = round(float(gb.balanced_accuracy.mean()), 4)

    # split optimism
    r = mean_of(bench, model=PRIMARY_MODEL, calibration=PRIMARY_CAL, split="random")
    c = mean_of(bench, model=PRIMARY_MODEL, calibration=PRIMARY_CAL, split="cluster")
    pr = r.groupby("drug").auroc.mean()
    pc = c.groupby("drug").auroc.mean()
    key["split_optimism_LR"] = round(float((pr - pc).mean()), 4)
    for m in ("RF", "HGB"):
        a = mean_of(bench, model=m, calibration=PRIMARY_CAL, split="random").groupby("drug").auroc.mean()
        b = mean_of(bench, model=m, calibration=PRIMARY_CAL, split="cluster").groupby("drug").auroc.mean()
        key[f"split_optimism_{m}"] = round(float((a - b).mean()), 4)

    # ---- Table 4: selective prediction operating points
    rows = []
    for panel in ("PI", "NRTI", "NNRTI"):
        g = sel[sel.panel == panel]
        rows.append({"panel": panel,
                     "full_coverage_error_pct": round(float((1 - g.accuracy).mean() * 100), 2),
                     "error_at_90pct_coverage": round(float(g.error_at_cov90.mean() * 100), 2),
                     "error_at_80pct_coverage": round(float(g.error_at_cov80.mean() * 100), 2),
                     "error_at_70pct_coverage": round(float(g.error_at_cov70.mean() * 100), 2),
                     "coverage_at_5pct_error": round(float(g.coverage_at_err5.mean() * 100), 2),
                     "coverage_at_10pct_error": round(float(g.coverage_at_err10.mean() * 100), 2)})
    g = sel
    rows.append({"panel": "All",
                 "full_coverage_error_pct": round(float((1 - g.accuracy).mean() * 100), 2),
                 "error_at_90pct_coverage": round(float(g.error_at_cov90.mean() * 100), 2),
                 "error_at_80pct_coverage": round(float(g.error_at_cov80.mean() * 100), 2),
                 "error_at_70pct_coverage": round(float(g.error_at_cov70.mean() * 100), 2),
                 "coverage_at_5pct_error": round(float(g.coverage_at_err5.mean() * 100), 2),
                 "coverage_at_10pct_error": round(float(g.coverage_at_err10.mean() * 100), 2)})
    t4 = pd.DataFrame(rows)
    t4.to_csv(TABLES / "table4_selective.csv", index=False)
    key["selective"] = {r["panel"]: r for r in rows}

    # ---- Table 5: ablations
    rows = []
    for variant, g in mix.groupby("variant"):
        rows.append({"ablation": "mixture encoding", "setting": variant,
                     "AUROC": ms(g.auroc), "Brier": ms(g.brier), "ECE": ms(g.ece),
                     "mean_isolates": round(float(g.n.mean()), 1),
                     "mean_features": round(float(g.n_features.mean()), 1)})
    fs = mean_of(feat, split=PRIMARY_SPLIT, model=PRIMARY_MODEL, calibration=PRIMARY_CAL)
    al = mean_of(bench, split=PRIMARY_SPLIT, model=PRIMARY_MODEL, calibration=PRIMARY_CAL)
    for name, g in [("major-DRM features", fs), ("all mutations", al)]:
        rows.append({"ablation": "feature set", "setting": name,
                     "AUROC": ms(g.auroc), "Brier": ms(g.brier), "ECE": ms(g.ece),
                     "mean_isolates": round(float(g.n.mean()), 1),
                     "mean_features": round(float(g.n_features.mean()), 1)})
    rows.append({"ablation": "feature set", "setting": "major-DRM count (baseline)",
                 "AUROC": ms(gb.auroc), "Brier": ms(gb.brier), "ECE": ms(gb.ece),
                 "mean_isolates": round(float(gb.n.mean()), 1), "mean_features": 0.0})
    t5 = pd.DataFrame(rows)
    t5.to_csv(TABLES / "table5_ablations.csv", index=False)
    key["mix_auroc"] = {v: round(float(g.auroc.mean()), 4) for v, g in mix.groupby("variant")}
    key["mix_n"] = {v: round(float(g.n.mean()), 1) for v, g in mix.groupby("variant")}
    key["feature_major_auroc"] = round(float(fs.auroc.mean()), 4)

    # ---- Table 6: explanation concordance
    t6 = conc.copy()
    t6["order"] = t6.panel.map(PANEL_ORDER)
    t6 = t6.sort_values(["reference", "order", "drug"]).drop(columns="order")
    t6 = t6[["reference", "panel", "drug", "n_features", "n_reference_in_features",
             "precision_at_5", "precision_at_10", "recall_at_20",
             "enrichment_at_10", "rank_auc"]].round(3)
    t6.to_csv(TABLES / "table6_concordance.csv", index=False)
    key["concordance"] = {}
    for ref, g in conc.groupby("reference"):
        key["concordance"][ref] = {
            "precision_at_5": round(float(g.precision_at_5.mean()), 3),
            "precision_at_10": round(float(g.precision_at_10.mean()), 3),
            "recall_at_20": round(float(g.recall_at_20.mean()), 3),
            "enrichment_at_10": round(float(g.enrichment_at_10.mean()), 2),
            "rank_auc": round(float(g.rank_auc.mean()), 3)}
        for panel, gp in g.groupby("panel"):
            key["concordance"][f"{ref}_{panel}"] = {
                "precision_at_5": round(float(gp.precision_at_5.mean()), 3),
                "precision_at_10": round(float(gp.precision_at_10.mean()), 3),
                "rank_auc": round(float(gp.rank_auc.mean()), 3)}

    (RESULTS / "key_numbers.json").write_text(json.dumps(key, indent=2))
    print(json.dumps(key, indent=2)[:4000])
    print("\ntables ->", TABLES)


if __name__ == "__main__":
    main()
