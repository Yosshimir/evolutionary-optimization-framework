from src.utils.mutation import gaussian_mutation
from src.utils.selection import tournament_selection

def evolutionary_programming(pop, fitness, func, max_eval, sd):
    evals = 0

    while evals < max_eval:
        new_pop = []
        new_fit = []

        for ind, fit in zip(pop, fitness):
            child = gaussian_mutation(ind, sd)
            cfit = func(child)

            new_pop.append(child)
            new_fit.append(cfit)

            evals += 1

        pop, fitness = tournament_selection(
            pop + new_pop,
            fitness + new_fit,
            3
        )

    return pop, fitness