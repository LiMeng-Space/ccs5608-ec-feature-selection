"""
common.py — shared code for the CCS5608 project
(Evolutionary feature selection for breast cancer diagnosis, WDBC).

实验 A（GA、GA+SA）和实验 B（DE、对照方法）都只调用这里的函数，
保证数据、切分、适应度和评估方式完全一致。

用法（每个人只需要写自己的搜索函数）：

    from common import run_experiment, fitness, N_FEATURES

    def my_search(X_tr, y_tr, clf_name, seed):
        # ... 用 fitness(mask, clf_name, X_tr, y_tr, seed) 给每个特征掩码打分 ...
        # mask: 长度 30 的 0/1 numpy 数组
        # history: 每代最优适应度的列表（对照方法没有，返回 None）
        return best_mask, history

    if __name__ == "__main__":
        run_experiment("GA", my_search)   # 结果写进 results/runs/ 和 results/convergence/

命令行参数（可以把实验分到几台电脑上跑）：
    python ga.py --clf svm knn --seeds 0-14
    python ga.py --clf rf --seeds 15-29
每个终端写自己的结果文件（文件名带上 --clf/--seeds），不会互相覆盖；
已经跑完的 (分类器, 种子) 会自动跳过，中断后重新运行即可续跑。

大概耗时（每次运行 = 种群 30 × 100 代 ≈ 3000 次适应度计算，有缓存会少一些）：
    SVM、KNN：约 1 分钟 / 次，30 次约半小时
    随机森林：约 5–8 分钟 / 次，30 次约 3–4 小时
    → RF 建议开 2–3 个终端，用不同的 --seeds 同时跑（例如 0-9、10-19、20-29）

约定：
- 标签 y：1 = 恶性 (malignant，正类)，0 = 良性 (benign)。
  注意 sklearn 原始数据里 0 才是恶性，load_data() 已经翻转过来了。
- 切分：分层 70/30，random_state = seed，种子统一用 0–29。
- 归一化：MinMaxScaler 放在 Pipeline 里，只在训练折上 fit，避免数据泄露。
- 适应度：0.99 × 5 折 CV 准确率 + 0.01 × (1 − 选中特征数 / 30)，越大越好。
- 种群 30、100 代（POP_SIZE、N_GEN），三种 EC 方法共用。
"""

import argparse
import csv
import glob
import os
import re
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------- settings
N_FEATURES = 30
POP_SIZE = 30
N_GEN = 100
ALPHA = 0.99            # weight of accuracy in the fitness
TEST_SIZE = 0.30
CV_FOLDS = 5
SEEDS = list(range(30))
CLASSIFIERS = ("svm", "knn", "rf")
RF_TREES_SEARCH = 20    # fewer trees during the search, for speed (~0.15 s per fitness call)
RF_TREES_FINAL = 100    # full forest for the final test-set evaluation

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

METRIC_COLUMNS = ["accuracy", "recall", "specificity", "precision", "f1", "auc",
                  "n_features", "runtime_s"]


# ---------------------------------------------------------------- data
def load_data():
    """Return X (569 x 30), y (1 = malignant, 0 = benign), feature names."""
    data = load_breast_cancer()
    y = 1 - data.target            # sklearn: 0 = malignant -> flip so malignant = 1
    return data.data, y, list(data.feature_names)


def split(seed):
    """Stratified 70/30 split. Same seed -> same split for every method (paired runs)."""
    X, y, _ = load_data()
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)


# ---------------------------------------------------------------- models
def make_model(clf_name, seed, final=False):
    """Min-max scaling + classifier, as one pipeline (scaler fitted on training data only)."""
    if clf_name == "svm":
        clf = SVC(kernel="rbf", random_state=seed)
    elif clf_name == "knn":
        clf = KNeighborsClassifier(n_neighbors=5)
    elif clf_name == "rf":
        trees = RF_TREES_FINAL if final else RF_TREES_SEARCH
        # n_jobs=1 during the search is faster for this small dataset; to use more CPU cores,
        # run several copies of your script with different --seeds instead.
        clf = RandomForestClassifier(n_estimators=trees, random_state=seed,
                                     n_jobs=-1 if final else 1)
    else:
        raise ValueError(f"unknown classifier: {clf_name}")
    return make_pipeline(MinMaxScaler(), clf)


# ---------------------------------------------------------------- fitness
_cache = {}


def cv_accuracy(mask, clf_name, X_tr, y_tr, seed):
    """Mean 5-fold CV accuracy on the training set, using only the selected features."""
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return 0.0
    key = (clf_name, seed, mask.tobytes(), X_tr.shape[0])
    if key not in _cache:
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
        scores = cross_val_score(make_model(clf_name, seed), X_tr[:, mask], y_tr, cv=cv)
        _cache[key] = float(scores.mean())
    return _cache[key]


def fitness(mask, clf_name, X_tr, y_tr, seed, alpha=ALPHA):
    """Fitness to MAXIMISE: alpha * CV accuracy + (1 - alpha) * (1 - k / 30)."""
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return 0.0
    acc = cv_accuracy(mask, clf_name, X_tr, y_tr, seed)
    return alpha * acc + (1 - alpha) * (1 - mask.sum() / N_FEATURES)


# ---------------------------------------------------------------- evaluation
def evaluate(mask, clf_name, X_tr, y_tr, X_te, y_te, seed):
    """Train on the full training set with the selected features, score on the test set."""
    mask = np.asarray(mask, dtype=bool)
    model = make_model(clf_name, seed, final=True)
    model.fit(X_tr[:, mask], y_tr)
    pred = model.predict(X_te[:, mask])
    if hasattr(model, "predict_proba") and clf_name != "svm":
        score = model.predict_proba(X_te[:, mask])[:, 1]
    else:
        score = model.decision_function(X_te[:, mask])
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_te, pred),
        "recall": recall_score(y_te, pred, zero_division=0),          # sensitivity
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "precision": precision_score(y_te, pred, zero_division=0),
        "f1": f1_score(y_te, pred, zero_division=0),
        "auc": roc_auc_score(y_te, score),
        "n_features": int(mask.sum()),
    }


# ---------------------------------------------------------------- experiment runner
def _parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def _done_runs(method, runs_dir):
    """(classifier, seed) pairs of this method already saved in any results file."""
    done = set()
    for path in glob.glob(os.path.join(runs_dir, "*.csv")):
        with open(path, newline="") as f:
            done |= {(r["classifier"], int(r["seed"])) for r in csv.DictReader(f)
                     if r["method"] == method}
    return done


def run_experiment(method, search_fn, classifiers=CLASSIFIERS, seeds=SEEDS, out_dir=RESULTS_DIR):
    """Run search_fn for every classifier x seed and append results to CSV files.

    search_fn(X_tr, y_tr, clf_name, seed) -> (mask, history)
        mask    : 0/1 array of length 30, the selected features
        history : list of best fitness per generation (or None for baselines)

    Writes
        results/runs/<method>.csv          one row per run (test-set metrics + mask)
        results/convergence/<method>.csv   seed, generation, best fitness
    Command-line flags --clf and --seeds override the defaults.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--clf", nargs="+", default=list(classifiers), choices=list(CLASSIFIERS))
    parser.add_argument("--seeds", default=None, help="e.g. 0-29 or 0-14 or 3,7,9")
    args, _ = parser.parse_known_args()
    classifiers = args.clf
    seeds = _parse_seeds(args.seeds) if args.seeds else list(seeds)

    # One file per terminal (method + the --clf/--seeds it was given), so several copies
    # of a script can run at the same time without writing into the same file.
    tag = ""
    if args.seeds or args.clf != list(CLASSIFIERS):
        tag = "__" + re.sub(r"[^A-Za-z0-9_-]", "_", "-".join(classifiers) + "_" + (args.seeds or "all"))
    runs_dir = os.path.join(out_dir, "runs")
    conv_dir = os.path.join(out_dir, "convergence")
    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(conv_dir, exist_ok=True)
    run_path = os.path.join(runs_dir, f"{method}{tag}.csv")
    conv_path = os.path.join(conv_dir, f"{method}{tag}.csv")
    done = _done_runs(method, runs_dir)
    run_fields = ["method", "classifier", "seed"] + METRIC_COLUMNS + ["mask"]

    for clf_name in classifiers:
        for seed in seeds:
            if (clf_name, seed) in done:
                continue
            X_tr, X_te, y_tr, y_te = split(seed)
            np.random.seed(seed)
            t0 = time.perf_counter()
            mask, history = search_fn(X_tr, y_tr, clf_name, seed)
            runtime = time.perf_counter() - t0
            mask = np.asarray(mask, dtype=int)
            if mask.sum() == 0:                       # never allow an empty subset
                mask[:] = 1
            row = evaluate(mask, clf_name, X_tr, y_tr, X_te, y_te, seed)
            row.update(method=method, classifier=clf_name, seed=seed,
                       runtime_s=round(runtime, 3), mask="".join(map(str, mask)))

            new_file = not os.path.exists(run_path)
            with open(run_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=run_fields)
                if new_file:
                    w.writeheader()
                w.writerow({k: row[k] for k in run_fields})

            if history is not None:
                new_file = not os.path.exists(conv_path)
                with open(conv_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if new_file:
                        w.writerow(["method", "classifier", "seed", "generation", "best_fitness"])
                    for g, val in enumerate(history):
                        w.writerow([method, clf_name, seed, g, round(float(val), 6)])

            print(f"[{method}] {clf_name} seed {seed:2d}: acc={row['accuracy']:.4f} "
                  f"k={row['n_features']:2d} time={runtime:.1f}s")
