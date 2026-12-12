# CCS5608 项目代码说明

## 文件夹结构

```
code/
  common.py      共用：读数据、切分、适应度、评估、分类器、实验运行器（已写好，不要改）
  analysis.py    共用：汇总全部结果，生成表格和图（已写好）
  ga.py          实验 A 写
  ga_sa.py       实验 A 写
  de.py          实验 B 写
  baselines.py   实验 B 写
results/
  runs/          每次运行一行（自动生成）
  convergence/   每代最优适应度（自动生成）
analysis/        analysis.py 生成的表格（summary.md、wilcoxon.csv 等）
figures/         analysis.py 生成的图
RESULTS_A.md     实验 A 的结果说明（给 Lola）
RESULTS_B.md     实验 B 的结果说明（给 Lola）
```

## 环境

```
pip install numpy pandas scipy scikit-learn matplotlib "deap==1.4.1"
```

用 `deap==1.4.1`：最新版 DEAP 依赖 moocore，Python 3.8 装不上。

## 每个人要做的

只需要写一个搜索函数，然后交给 `run_experiment`：

```python
import numpy as np
from common import run_experiment, fitness, N_FEATURES, POP_SIZE, N_GEN

def ga_search(X_tr, y_tr, clf_name, seed):
    rng = np.random.default_rng(seed)
    # 个体 = 长度 30 的 0/1 数组；打分用 fitness(mask, clf_name, X_tr, y_tr, seed)，越大越好
    # 种群 POP_SIZE = 30，代数 N_GEN = 100
    history = []                      # 每代记录一次当前最优适应度
    ...
    return best_mask, history         # 对照方法没有 history，返回 None

if __name__ == "__main__":
    run_experiment("GA", ga_search)
```

方法名统一用：`GA`、`GA-SA`、`DE`、`ALL`、`MI`、`RFE`（汇总脚本按这些名字排序和配色）。

## 运行

```
cd code
python ga.py                         # 全部：3 个分类器 × 30 个种子
python ga.py --clf svm knn           # 只跑 SVM 和 KNN
python ga.py --clf rf --seeds 0-9    # 随机森林较慢，可以开几个终端分段跑
python ga.py --clf rf --seeds 10-19
python ga.py --clf rf --seeds 20-29
```

- 中断后重新运行同一条命令会自动续跑，已完成的不会重复。
- 大概耗时：SVM、KNN 约 1 分钟一次；随机森林约 5–8 分钟一次。

## 最后汇总（实验 B 负责）

A、B 的结果都在 `results/` 里之后：

```
cd code
python analysis.py
```

生成 `analysis/summary.md`（均值 ± 标准差表格）、`analysis/wilcoxon.csv`、`analysis/feature_freq.csv`，
以及 `figures/` 里的准确率箱线图、收敛曲线、特征频率热力图。

## 统一约定（已经写在 common.py 里）

- 标签：1 = 恶性（正类），0 = 良性
- 分层 70/30 切分，种子 0–29；同一种子下所有方法用同一个切分（配对比较）
- 归一化在交叉验证的每一折内部做，测试集在搜索时完全不用
- 适应度 = 0.99 × 5 折 CV 准确率 + 0.01 × (1 − 特征数/30)
- 随机森林：搜索时 20 棵树，最终测试时 100 棵树
