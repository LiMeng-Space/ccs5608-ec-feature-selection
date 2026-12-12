"""
analysis.py — combine every method's results into the tables and figures for the report.

运行方式（等 A、B 的结果都放进 results/ 之后）：
    python analysis.py

读取 results/runs/ 和 results/convergence/ 下的所有 CSV，生成：
    analysis/summary.csv         每个 方法 × 分类器 的各项指标 均值、标准差
    analysis/summary.md          同上，"均值 ± 标准差" 格式，可直接给 Lola 抄进报告
    analysis/wilcoxon.csv        每个分类器内，准确率最高的方法 vs 其他方法（配对 Wilcoxon）
    analysis/feature_freq.csv    每个特征在 30 次运行中被选中的比例
    figures/accuracy_boxplot.png 测试集准确率分布（三个分类器各一格）
    figures/convergence_<clf>.png 三种 EC 方法的平均收敛曲线
    figures/feature_freq_heatmap.png 特征被选中频率热力图

方法名约定（文件名也用这些）：GA, GA-SA, DE, ALL, MI, RFE
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import CLASSIFIERS, load_data

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(ROOT, "results")
TABLE_DIR = os.path.join(ROOT, "analysis")
FIG_DIR = os.path.join(ROOT, "figures")

METRICS = ["accuracy", "recall", "specificity", "precision", "f1", "auc", "n_features", "runtime_s"]
EC_METHODS = ["GA", "DE", "GA-SA"]
METHOD_ORDER = ["GA", "DE", "GA-SA", "ALL", "MI", "RFE"]
CLF_LABEL = {"svm": "SVM", "knn": "KNN", "rf": "Random Forest"}

# Fixed colours: one per EC method (never re-assigned), baselines in neutral grey.
COLOR = {"GA": "#257de0", "DE": "#f47230", "GA-SA": "#00b894"}
BASELINE_GREY = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def ordered(methods):
    known = [m for m in METHOD_ORDER if m in methods]
    return known + sorted(m for m in methods if m not in METHOD_ORDER)


def load_runs():
    files = glob.glob(os.path.join(RESULTS_DIR, "runs", "*.csv"))
    if not files:
        raise SystemExit(f"No result files found in {RESULTS_DIR}")
    df = pd.concat([pd.read_csv(f, dtype={"mask": str}) for f in files], ignore_index=True)
    return df.drop_duplicates(subset=["method", "classifier", "seed"], keep="last")


def summary_tables(df):
    g = df.groupby(["method", "classifier"])
    mean, std, n = g[METRICS].mean(), g[METRICS].std(), g.size().rename("runs")
    flat = pd.concat({"mean": mean, "std": std}, axis=1)
    flat.columns = [f"{m}_{stat}" for stat, m in flat.columns]
    # Runtime: report the median too, because a run is inflated if the computer slept.
    flat = flat.join(g["runtime_s"].median().rename("runtime_s_median")).join(n).reset_index()
    flat.to_csv(os.path.join(TABLE_DIR, "summary.csv"), index=False, float_format="%.4f")

    lines = ["# Summary (test set, mean ± std over runs)", ""]
    for clf in CLASSIFIERS:
        sub = flat[flat.classifier == clf]
        if sub.empty:
            continue
        lines += [f"## {CLF_LABEL[clf]}", "",
                  "| Method | Runs | Accuracy | Recall | Specificity | F1 | AUC | Features | Runtime (s, median) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for m in ordered(sub.method.tolist()):
            r = sub[sub.method == m].iloc[0]
            cell = lambda k, d=4: f"{r[k + '_mean']:.{d}f} ± {r[k + '_std']:.{d}f}"
            lines.append(f"| {m} | {int(r['runs'])} | {cell('accuracy')} | {cell('recall')} | "
                         f"{cell('specificity')} | {cell('f1')} | {cell('auc')} | "
                         f"{cell('n_features', 1)} | {r['runtime_s_median']:.1f} |")
        lines.append("")
    best = flat.sort_values(["accuracy_mean", "n_features_mean"], ascending=[False, True]).iloc[0]
    lines.append(f"**Best combination by mean accuracy:** {best.method} + {CLF_LABEL[best.classifier]} "
                 f"({best.accuracy_mean:.4f}, {best.n_features_mean:.1f} features on average)")
    with open(os.path.join(TABLE_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return flat


def wilcoxon_tests(df, metrics=("accuracy", "n_features")):
    rows = []
    for clf in CLASSIFIERS:
        sub = df[df.classifier == clf]
        if sub.empty:
            continue
        best = sub.groupby("method").accuracy.mean().idxmax()
        for metric in metrics:
            wide = sub.pivot(index="seed", columns="method", values=metric)
            for other in ordered(wide.columns.tolist()):
                if other == best:
                    continue
                pair = wide[[best, other]].dropna()
                diff = pair[best] - pair[other]
                if len(pair) < 5:
                    p = np.nan
                elif np.allclose(diff, 0):
                    p = 1.0
                else:
                    p = wilcoxon(pair[best], pair[other], zero_method="zsplit").pvalue
                rows.append({"classifier": clf, "metric": metric, "best_method": best,
                             "other_method": other, "n_pairs": len(pair),
                             "best_mean": pair[best].mean(), "other_mean": pair[other].mean(),
                             "p_value": p, "significant_0.05": bool(p < 0.05) if p == p else None})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TABLE_DIR, "wilcoxon.csv"), index=False, float_format="%.4g")
    return out


def accuracy_boxplot(df):
    clfs = [c for c in CLASSIFIERS if c in df.classifier.unique()]
    fig, axes = plt.subplots(1, len(clfs), figsize=(3.4 * len(clfs), 3.2), sharey=True, squeeze=False)
    for ax, clf in zip(axes[0], clfs):
        sub = df[df.classifier == clf]
        methods = ordered(sub.method.unique().tolist())
        data = [sub[sub.method == m].accuracy.values for m in methods]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True,
                        medianprops={"color": TEXT, "linewidth": 1.5},
                        whiskerprops={"color": TEXT_2}, capprops={"color": TEXT_2},
                        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TEXT_2,
                                    "markeredgecolor": "none"})
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(COLOR.get(m, BASELINE_GREY))
            patch.set_alpha(0.85)
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(methods) + 1), methods, rotation=30)
        ax.set_title(CLF_LABEL[clf], color=TEXT, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Test accuracy")
    fig.savefig(os.path.join(FIG_DIR, "accuracy_boxplot.png"))
    plt.close(fig)


def convergence_plots():
    files = glob.glob(os.path.join(RESULTS_DIR, "convergence", "*.csv"))
    if not files:
        return
    conv = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for clf in CLASSIFIERS:
        sub = conv[conv.classifier == clf]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for m in ordered(sub.method.unique().tolist()):
            stats = sub[sub.method == m].groupby("generation").best_fitness.agg(["mean", "std"])
            c = COLOR.get(m, BASELINE_GREY)
            ax.plot(stats.index, stats["mean"], color=c, linewidth=2, label=m)
            ax.fill_between(stats.index, stats["mean"] - stats["std"], stats["mean"] + stats["std"],
                            color=c, alpha=0.12, linewidth=0)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best fitness (mean ± std)")
        ax.set_title(f"Convergence — {CLF_LABEL[clf]}", color=TEXT, fontsize=10)
        ax.legend(frameon=False, loc="lower right")
        fig.savefig(os.path.join(FIG_DIR, f"convergence_{clf}.png"))
        plt.close(fig)


def feature_frequency(df):
    _, _, names = load_data()
    ec = df[df.method.isin(EC_METHODS + ["MI", "RFE"])].dropna(subset=["mask"])
    if ec.empty:
        return
    cols = {}
    for (m, clf), sub in ec.groupby(["method", "classifier"]):
        masks = np.array([[int(ch) for ch in s.zfill(len(names))] for s in sub["mask"]])
        cols[f"{m} / {CLF_LABEL[clf]}"] = masks.mean(axis=0)
    order = [f"{m} / {CLF_LABEL[c]}" for m in ordered(ec.method.unique().tolist())
             for c in CLASSIFIERS if f"{m} / {CLF_LABEL[c]}" in cols]
    freq = pd.DataFrame(cols, index=names)[order]
    freq.to_csv(os.path.join(TABLE_DIR, "feature_freq.csv"), float_format="%.3f")

    fig, ax = plt.subplots(figsize=(0.75 * len(order) + 3, 9))
    im = ax.imshow(freq.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(order)), order, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(freq.shape[0]):
        for j in range(freq.shape[1]):
            v = freq.values[i, j]
            ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.6 else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Share of runs that selected the feature")
    ax.set_title("Feature selection frequency (%)", color=TEXT, fontsize=10)
    fig.savefig(os.path.join(FIG_DIR, "feature_freq_heatmap.png"))
    plt.close(fig)


def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    df = load_runs()
    summary_tables(df)
    wilcoxon_tests(df)
    accuracy_boxplot(df)
    convergence_plots()
    feature_frequency(df)
    counts = df.groupby(["method", "classifier"]).size()
    print("Runs found per method x classifier:")
    print(counts.to_string())
    print(f"\nTables -> {os.path.abspath(TABLE_DIR)}\nFigures -> {os.path.abspath(FIG_DIR)}")


if __name__ == "__main__":
    main()
