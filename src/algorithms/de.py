import numpy as np


def differential_evolution(pop, fitness, func, max_eval, F=0.7, CR=0.8):
    evals = 0
    pop = np.array(pop)

    while evals < max_eval:
        new_pop = []
        new_fit = []

        for i in range(len(pop)):
            idxs = [idx for idx in range(len(pop)) if idx != i]
            a, b, c = pop[np.random.choice(idxs, 3, replace=False)]

            mutant = a + F * (b - c)

            cross = np.random.rand(len(pop[i])) < CR
            trial = np.where(cross, mutant, pop[i])

            f_trial = func(trial)

            if f_trial < fitness[i]:
                new_pop.append(list(trial))
                new_fit.append(f_trial)
            else:
                new_pop.append(list(pop[i]))
                new_fit.append(fitness[i])

            evals += 1
            if evals >= max_eval:
                break

        pop = np.array(new_pop)
        fitness = new_fit

    return pop.tolist(), fitness