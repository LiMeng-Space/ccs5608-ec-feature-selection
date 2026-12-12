"""
ga.py — Genetic Algorithm (GA) wrapper feature selection, built with DEAP.

运行：
    python ga.py                         # 3 个分类器 × 30 个种子
    python ga.py --clf svm --seeds 0     # 试跑一次
    python ga.py --clf rf --seeds 0-9    # 随机森林分段跑

GA 设置（与提案一致）：
    个体     30 位 0/1 串，1 = 选中该特征
    种群     30，进化 100 代
    选择     锦标赛选择，k = 3
    交叉     均匀交叉，交叉概率 0.8（每一位交换概率 0.5）
    变异     位翻转，每一位翻转概率 1/30
    精英保留  每代把当前最优个体直接保留到下一代
"""

import random

import numpy as np
from deap import base, creator, tools

from common import N_FEATURES, N_GEN, POP_SIZE, fitness, run_experiment

CX_PROB = 0.8          # probability that a pair of parents is crossed
CX_INDPB = 0.5         # uniform crossover: chance each gene is swapped
MUT_INDPB = 1.0 / N_FEATURES
TOURN_SIZE = 3

# DEAP classes are created once per process.
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


def make_toolbox(X_tr, y_tr, clf_name, seed):
    tb = base.Toolbox()
    tb.register("attr_bit", random.randint, 0, 1)
    tb.register("individual", tools.initRepeat, creator.Individual, tb.attr_bit, n=N_FEATURES)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", lambda ind: (fitness(ind, clf_name, X_tr, y_tr, seed),))
    tb.register("mate", tools.cxUniform, indpb=CX_INDPB)
    tb.register("mutate", tools.mutFlipBit, indpb=MUT_INDPB)
    tb.register("select", tools.selTournament, tournsize=TOURN_SIZE)
    return tb


def evaluate_invalid(tb, population):
    """Evaluate every individual whose fitness is not yet known."""
    for ind in population:
        if not ind.fitness.valid:
            ind.fitness.values = tb.evaluate(ind)


def ga_generation(tb, pop):
    """One GA generation: elitism + tournament selection + uniform crossover + bit-flip mutation."""
    elite = tb.clone(tools.selBest(pop, 1)[0])
    offspring = [tb.clone(ind) for ind in tb.select(pop, len(pop) - 1)]
    for a, b in zip(offspring[::2], offspring[1::2]):
        if random.random() < CX_PROB:
            tb.mate(a, b)
            del a.fitness.values, b.fitness.values
    for ind in offspring:
        before = list(ind)
        tb.mutate(ind)
        if list(ind) != before:
            del ind.fitness.values
    new_pop = [elite] + offspring
    evaluate_invalid(tb, new_pop)
    return new_pop


def ga_search(X_tr, y_tr, clf_name, seed):
    random.seed(seed)
    np.random.seed(seed)
    tb = make_toolbox(X_tr, y_tr, clf_name, seed)
    pop = tb.population(n=POP_SIZE)
    evaluate_invalid(tb, pop)

    history = [tools.selBest(pop, 1)[0].fitness.values[0]]      # generation 0
    for _ in range(N_GEN):
        pop = ga_generation(tb, pop)
        history.append(tools.selBest(pop, 1)[0].fitness.values[0])

    best = tools.selBest(pop, 1)[0]
    return np.array(best, dtype=int), history


if __name__ == "__main__":
    run_experiment("GA", ga_search)
