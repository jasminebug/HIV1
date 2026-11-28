"""Publication figures for the CARE-HIV study."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pathlib import Path

from . import config as C
from . import data as D
from . import evaluate as E
from .plotstyle import (CAT, CAL_COLOUR, GREY, LABEL, LIGHT_GREY, MODEL_COLOUR,
                        PANEL_COLOUR, SPLIT_COLOUR, apply_style, save)

from .paths import RESULTS  # noqa: E402
FIGS = RESULTS / "figures"
PRIMARY_MODEL = "LR"
PRIMARY_CAL = "isotonic"
PANELS = ["PI", "NRTI", "NNRTI"]


def load_predictions():
    out = {}
    for panel, drugs in C.DRUGS.items():
        for drug in drugs:
            f = RESULTS / "predictions" / f"{panel}_{drug}.npz"
            if f.exists():
                out[(panel, drug)] = dict(np.load(f))
    return out


# ---------------------------------------------------------------- Figure 1
def fig_framework():
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.1); ax.axis("off"); ax.grid(False)
    blocks = [
        (0.1, "Stanford HIVDB\ngenotype-phenotype", "1 808 / 1 498 / 1 765\nisolates (PhenoSense)", CAT[0]),
        (2.1, "Mixture-aware\nencoding", "multi-hot amino-acid\nsubstitutions", CAT[2]),
        (4.1, "Cluster-aware\nCV + calibration", "95 % identity groups\nPlatt / isotonic", CAT[1]),
        (6.1, "Selective\nprediction", "abstain below\nconfidence target", CAT[3]),
        (8.1, "Concordant\nexplanation", "SHAP ranking vs.\nSDRM / major DRMs", GREY),
    ]
    for x, title, sub, colour in blocks:
        ax.add_patch(FancyBboxPatch((x, 0.75), 1.75, 1.5,
                                    boxstyle="round,pad=0.06,rounding_size=0.12",
                                    linewidth=1.1, edgecolor=colour,
                                    facecolor=colour, alpha=0.10))
        ax.text(x + 0.875, 1.78, title, ha="center", va="center",
                fontsize=7.2, color="#111111", weight="bold")
        ax.text(x + 0.875, 1.14, sub, ha="center", va="center",
                fontsize=6.1, color=GREY)
    for x in (1.85, 3.85, 5.85, 7.85):
        ax.add_patch(FancyArrowPatch((x, 1.5), (x + 0.25, 1.5),
                                     arrowstyle="-|>", mutation_scale=9,
                                     linewidth=1.0, color=GREY))
    ax.text(5.0, 0.30, "Output: a calibrated probability of reduced susceptibility, "
                       "an abstention flag, and a ranked mutation explanation",
            ha="center", va="center", fontsize=7, color="#111111", style="italic")
    save(fig, FIGS / "fig1_framework")


# ---------------------------------------------------------------- Figure 2
def fig_discrimination(bench):
    d = bench[(bench.model == PRIMARY_MODEL) & (bench.calibration == PRIMARY_CAL)
              & (bench.split == "cluster")]
    g = d.groupby(["panel", "drug"]).agg(
        auroc=("auroc", "mean"), auroc_sd=("auroc", "std"),
        auprc=("auprc", "mean"), auprc_sd=("auprc", "std"),
        n=("n", "first"), prev=("prevalence", "first")).reset_index()
    g["order"] = g.panel.map({p: i for i, p in enumerate(PANELS)})
    g = g.sort_values(["order", "auroc"], ascending=[True, True]).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    ypos = np.arange(len(g))
    for ax, metric, label in zip(axes, ["auroc", "auprc"], ["AUROC", "AUPRC"]):
        for panel in PANELS:
            m = g.panel == panel
            ax.errorbar(g.loc[m, metric], ypos[m.values],
                        xerr=g.loc[m, f"{metric}_sd"].fillna(0),
                        fmt="o", color=PANEL_COLOUR[panel], ecolor=LIGHT_GREY,
                        elinewidth=0.9, capsize=1.8, markersize=4.5,
                        label=panel if metric == "auroc" else None)
        ax.set_xlabel(label)
        ax.set_xlim(0.55, 1.005)
        ax.axvline(0.9, color=LIGHT_GREY, linewidth=0.7, linestyle=":")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([f"{r.drug}  (n={int(r.n)})" for r in g.itertuples()])
    for i, r in enumerate(g.itertuples()):
        axes[0].annotate(f"{r.auroc:.3f}", (r.auroc, i), textcoords="offset points",
                         xytext=(6, 0), va="center", fontsize=6, color=GREY)
        axes[1].annotate(f"{r.auprc:.3f}", (r.auprc, i), textcoords="offset points",
                         xytext=(6, 0), va="center", fontsize=6, color=GREY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.945), title="Drug class",
               title_fontsize=7, columnspacing=1.6)
    fig.suptitle("Cluster-aware cross-validated discrimination, calibrated model",
                 fontsize=9, y=1.0)
    save(fig, FIGS / "fig2_discrimination")


# ---------------------------------------------------------------- Figure 3
def reliability_points(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    xs, ys, ws = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() >= 10:
            xs.append(p[m].mean()); ys.append(y[m].mean()); ws.append(m.sum())
    return np.array(xs), np.array(ys), np.array(ws)


def fig_calibration(bench, preds):
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.45, wspace=0.28)

    for j, panel in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, j])
        ax.plot([0, 1], [0, 1], color=LIGHT_GREY, linewidth=0.8, linestyle="--")
        for cal in ("uncalibrated", "isotonic"):
            ys_all, ps_all = [], []
            for (pn, drug), z in preds.items():
                if pn != panel:
                    continue
                key = f"cluster|RF|{cal}"
                if key in z:
                    ok = ~np.isnan(z[key])
                    ys_all.append(z["y"][ok]); ps_all.append(z[key][ok])
            if not ys_all:
                continue
            y = np.concatenate(ys_all); p = np.concatenate(ps_all)
            xs, ys, ws = reliability_points(y, p)
            ece, _ = E.expected_calibration_error(y, p)
            ax.plot(xs, ys, "-o", color=CAL_COLOUR[cal], markersize=3.5,
                    label=f"{LABEL[cal]} (ECE {ece:.3f})")
        ax.set_title(f"{panel}", fontsize=8.5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted probability")
        if j == 0:
            ax.set_ylabel("Observed frequency")
        ax.legend(loc="upper left", fontsize=6.2)

    ax = fig.add_subplot(gs[1, :])
    sub = bench[(bench.split == "cluster") & (bench.model != "DRM-count")]
    piv = sub.groupby(["model", "calibration"])["ece"].mean().unstack()
    piv = piv.reindex(index=["LR", "RF", "HGB"],
                      columns=["uncalibrated", "platt", "isotonic"])
    xs = np.arange(len(piv.index)); width = 0.24
    for i, cal in enumerate(piv.columns):
        off = (i - 1) * (width + 0.015)
        bars = ax.bar(xs + off, piv[cal].values, width,
                      color=CAL_COLOUR[cal], label=LABEL[cal],
                      edgecolor="white", linewidth=1.0)
        for b, v in zip(bars, piv[cal].values):
            ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=6, color=GREY)
    ax.set_xticks(xs); ax.set_xticklabels([LABEL[m] for m in piv.index])
    ax.set_ylabel("Expected calibration error")
    ax.set_title("Mean ECE across 18 drugs, cluster-aware evaluation", fontsize=8.5)
    ax.legend(ncol=3, loc="upper right")
    ax.set_ylim(0, piv.values.max() * 1.28)
    save(fig, FIGS / "fig3_calibration")


# ---------------------------------------------------------------- Figure 4
def fig_selective(bench, preds):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0),
                             gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})
    ax = axes[0]
    for panel in PANELS:
        ys, ps = [], []
        for (pn, drug), z in preds.items():
            if pn != panel:
                continue
            key = f"cluster|{PRIMARY_MODEL}|{PRIMARY_CAL}"
            if key in z:
                ok = ~np.isnan(z[key])
                ys.append(z["y"][ok]); ps.append(z[key][ok])
        y = np.concatenate(ys); p = np.concatenate(ps)
        cov, err, aurc = E.risk_coverage(y, p)
        ax.plot(cov * 100, err * 100, color=PANEL_COLOUR[panel],
                label=f"{panel} (AURC {aurc:.3f})")
    ax.axhline(5, color=GREY, linewidth=0.8, linestyle=":")
    ax.annotate("5 % error target", (8, 5.4), fontsize=6.3, color=GREY)
    ax.set_xlabel("Coverage (% of isolates reported)")
    ax.set_ylabel("Selective error (%)")
    ax.set_title("Risk-coverage behaviour", fontsize=8.5)
    ax.legend(loc="upper left")

    ax = axes[1]
    sub = bench[(bench.split == "cluster") & (bench.calibration == PRIMARY_CAL)
                | ((bench.split == "cluster") & (bench.model == "DRM-count"))]
    g = sub.groupby("model")["coverage_at_err5"].mean().reindex(
        ["DRM-count", "HGB", "RF", "LR"]) * 100
    short = {"DRM-count": "Major-DRM count", "HGB": "Gradient boosting",
             "RF": "Random forest", "LR": "Logistic regression"}
    bars = ax.barh([short[m] for m in g.index], g.values,
                   color=[MODEL_COLOUR[m] for m in g.index],
                   edgecolor="white", linewidth=1.0, height=0.62)
    ax.tick_params(axis="y", labelsize=7, pad=2)
    for b, v in zip(bars, g.values):
        ax.annotate(f"{v:.1f}%", (v, b.get_y() + b.get_height() / 2),
                    textcoords="offset points", xytext=(4, 0),
                    va="center", fontsize=6.6, color=GREY)
    ax.set_xlabel("Coverage attainable at ≤ 5 % selective error (%)")
    ax.set_xlim(0, 108)
    ax.set_title("Clinically usable coverage", fontsize=8.5)
    save(fig, FIGS / "fig4_selective")


# ---------------------------------------------------------------- Figure 5
def fig_attribution(attr, top_n=12):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.0),
                             gridspec_kw={"wspace": 0.70,
                                          "width_ratios": [1.45, 1.15, 0.90]})
    for ax, panel in zip(axes, PANELS):
        a = attr[attr.panel == panel]
        drugs = [d for d in C.DRUGS[panel] if d in set(a.drug)]
        score = (a.groupby("mutation")["mean_abs_shap"].mean()
                 .sort_values(ascending=False))
        muts = list(score.index[:top_n])
        M = np.zeros((len(muts), len(drugs)))
        for j, drug in enumerate(drugs):
            s = a[a.drug == drug].set_index("mutation")["mean_abs_shap"]
            for i, mu in enumerate(muts):
                M[i, j] = s.get(mu, 0.0)
        im = ax.imshow(M, cmap="Blues", aspect="auto",
                       vmin=0, vmax=np.percentile(M, 99))
        ax.set_xticks(range(len(drugs)))
        ax.set_xticklabels(drugs, rotation=45, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(muts)))
        labels = [f"{m}*" if m in C.SDRM[panel] else m for m in muts]
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_title(panel, fontsize=8.5)
        ax.grid(False)
        cb = plt.colorbar(im, ax=ax, fraction=0.040, pad=0.04)
        cb.ax.tick_params(labelsize=5.5)
        cb.outline.set_visible(False)
    fig.suptitle("Mean |SHAP| attribution per mutation  "
                 "(* = WHO surveillance drug-resistance mutation)",
                 fontsize=8.5, y=1.02)
    save(fig, FIGS / "fig5_attribution")


# ---------------------------------------------------------------- Figure 6
def fig_ablations(bench, feat, mix):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0),
                             gridspec_kw={"wspace": 0.46})

    # (a) split scheme, paired across drugs
    ax = axes[0]
    d = bench[(bench.model == PRIMARY_MODEL) & (bench.calibration == PRIMARY_CAL)]
    piv = d.groupby(["drug", "split"])["auroc"].mean().unstack()
    for drug, row in piv.iterrows():
        ax.plot([0, 1], [row["random"], row["cluster"]],
                color=LIGHT_GREY, linewidth=0.8, zorder=1)
    ax.scatter(np.zeros(len(piv)), piv["random"], s=16,
               color=SPLIT_COLOUR["random"], zorder=2, label="Random")
    ax.scatter(np.ones(len(piv)), piv["cluster"], s=16,
               color=SPLIT_COLOUR["cluster"], zorder=2, label="Cluster-aware")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Random", "Cluster-aware"], fontsize=7)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("AUROC")
    ax.set_title("(a) Evaluation protocol", fontsize=8)
    delta = (piv["random"] - piv["cluster"]).mean()
    lo = min(piv.min().min() - 0.01, 0.74)
    ax.set_ylim(lo, 1.005)
    ax.annotate(f"mean optimism of the random split: +{delta:.4f} AUROC",
                (0.5, lo + 0.008), ha="center", fontsize=6.0, color=GREY)

    # (b) mixture encoding
    ax = axes[1]
    order = ["drop_mixed", "first_only", "multi_hot"]
    names = ["Drop\nmixtures", "First\nAA only", "Multi-hot\n(ours)"]
    g = mix.groupby("variant")[["auroc", "n"]].mean().reindex(order)
    bars = ax.bar(names, g["auroc"], color=[LIGHT_GREY, CAT[0], CAT[2]],
                  edgecolor="white", linewidth=1.0, width=0.6)
    for b, (v, n) in zip(bars, zip(g["auroc"], g["n"])):
        ax.annotate(f"{v:.3f}\nn̄={n:.0f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 2),
                    ha="center", fontsize=6.2, color=GREY)
    ax.set_ylim(0.85, 0.96); ax.set_ylabel("AUROC")
    ax.set_title("(b) Mixture handling", fontsize=8)
    ax.tick_params(axis="x", labelsize=6.5)

    # (c) feature set
    ax = axes[2]
    base = bench[(bench.split == "cluster") & (bench.model == PRIMARY_MODEL)
                 & (bench.calibration == PRIMARY_CAL)]["auroc"].mean()
    fsub = feat[(feat.split == "cluster") & (feat.model == PRIMARY_MODEL)
                & (feat.calibration == PRIMARY_CAL)]["auroc"].mean()
    drm = bench[(bench.split == "cluster") & (bench.model == "DRM-count")]["auroc"].mean()
    vals = [drm, fsub, base]
    names = ["DRM\ncount", "DRM\nfeatures", "All\nmutations"]
    bars = ax.bar(names, vals, color=[LIGHT_GREY, CAT[0], CAT[2]],
                  edgecolor="white", linewidth=1.0, width=0.6)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 2),
                    ha="center", fontsize=6.4, color=GREY)
    ax.set_ylim(0.85, 0.97); ax.set_ylabel("AUROC")
    ax.set_title("(c) Feature set", fontsize=8)
    ax.tick_params(axis="x", labelsize=6.8)
    save(fig, FIGS / "fig6_ablations")


def main():
    apply_style()
    FIGS.mkdir(parents=True, exist_ok=True)
    bench = pd.read_csv(RESULTS / "benchmark_raw.csv")
    feat = pd.read_csv(RESULTS / "ablation_features_raw.csv")
    mix = pd.read_csv(RESULTS / "ablation_mixtures.csv")
    attr = pd.read_csv(RESULTS / "explanations_attributions.csv")
    preds = load_predictions()
    fig_framework()
    fig_discrimination(bench)
    fig_calibration(bench, preds)
    fig_selective(bench, preds)
    fig_attribution(attr)
    fig_ablations(bench, feat, mix)
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
