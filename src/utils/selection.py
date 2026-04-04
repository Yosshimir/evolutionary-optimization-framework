import numpy as np

def tournament_selection(population, fitness, size):
    victories = [0]*len(population)

    for i in range(len(population)):
        opponents = np.random.choice(
            [x for x in range(len(population)) if x != i],
            size,
            replace=False
        )

        for j in opponents:
            if fitness[i] < fitness[j]:
                victories[i] += 1

    selected = np.argsort(victories)[-len(population):]
    return [population[i] for i in selected], [fitness[i] for i in selected]