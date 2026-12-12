"""
ga_sa.py — hybrid GA + Simulated Annealing (GA-SA) wrapper feature selection.

运行：
    python ga_sa.py                      # 3 个分类器 × 30 个种子
    python ga_sa.py --clf svm --seeds 0  # 试跑一次

做法：
    每一代先按 GA 正常进化（和 ga.py 完全相同的算子和参数），
    然后取出当代最优个体，用模拟退火在它附近做局部搜索：
        - 每步随机翻转 1 位，得到邻居解
        - 邻居更好就接受；更差则以概率 exp(Δ / T) 接受（Δ < 0）
        - 每代做 SA_STEPS 步；温度 T 从 T0 = 1 开始，每代乘以 0.95
    如果 SA 找到比当代最优更好的解，就用它替换种群里最差的个体。

Δ 用"百分点"计（适应度 × 100），这样 T = 1 时
    差 0.5 个百分点 → 约 61% 概率接受；T 降到 0.1 时 → 不到 1%。
"""

import math
import random

import numpy as np
from deap import tools

from common import N_GEN, POP_SIZE, fitness, run_experiment
from ga import evaluate_invalid, ga_generation, make_toolbox

T0 = 1.0               # initial temperature
COOLING = 0.95         # T <- T * COOLING after every generation
SA_STEPS = 5           # SA moves per generation


def simulated_annealing(start, start_fit, T, clf_name, X_tr, y_tr, seed):
    """Bit-flip SA chain from `start`. Returns the best solution found and its fitness."""
    current, cur_fit = list(start), start_fit
    best, best_fit = list(start), start_fit
    for _ in range(SA_STEPS):
        neighbour = list(current)
        i = random.randrange(len(neighbour))
        neighbour[i] = 1 - neighbour[i]
        nb_fit = fitness(neighbour, clf_name, X_tr, y_tr, seed)
        delta = (nb_fit - cur_fit) * 100            # in percentage points
        if delta >= 0 or random.random() < math.exp(delta / T):
            current, cur_fit = neighbour, nb_fit
            if cur_fit > best_fit:
                best, best_fit = list(current), cur_fit
    return best, best_fit


def ga_sa_search(X_tr, y_tr, clf_name, seed):
    random.seed(seed)
    np.random.seed(seed)
    tb = make_toolbox(X_tr, y_tr, clf_name, seed)
    pop = tb.population(n=POP_SIZE)
    evaluate_invalid(tb, pop)

    T = T0
    history = [tools.selBest(pop, 1)[0].fitness.values[0]]      # generation 0
    for _ in range(N_GEN):
        pop = ga_generation(tb, pop)

        elite = tools.selBest(pop, 1)[0]
        sa_best, sa_fit = simulated_annealing(elite, elite.fitness.values[0], T,
                                              clf_name, X_tr, y_tr, seed)
        if sa_fit > elite.fitness.values[0]:
            worst = tools.selWorst(pop, 1)[0]
            worst[:] = sa_best
            worst.fitness.values = (sa_fit,)
        T *= COOLING

        history.append(tools.selBest(pop, 1)[0].fitness.values[0])

    best = tools.selBest(pop, 1)[0]
    return np.array(best, dtype=int), history


if __name__ == "__main__":
    run_experiment("GA-SA", ga_sa_search)
