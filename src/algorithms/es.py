import numpy as np
from src.utils.mutation import gaussian_mutation
from src.utils.selection import tournament_selection


def recombination(parent1, parent2):
    child = []
    for a, b in zip(parent1, parent2):
        child.append(a if np.random.rand() < 0.5 else b)
    return child


def evolution_strategies(pop, fitness, func, max_eval, sd, num_children=100):
    evals = 0

    while evals < max_eval:
        children = []
        children_fit = []

        for _ in range(num_children):
            i, j = np.random.choice(len(pop), 2, replace=False)

            child = recombination(pop[i], pop[j])
            child = gaussian_mutation(child, sd)
            cfit = func(child)

            children.append(child)
            children_fit.append(cfit)

            evals += 1
            if evals >= max_eval:
                break

        # (μ + λ) selection
        pop, fitness = tournament_selection(
            pop + children,
            fitness + children_fit,
            3
        )

    return pop, fitness