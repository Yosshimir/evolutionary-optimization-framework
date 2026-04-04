import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib.pyplot as plt

from src.functions.sphere import sphere
from src.functions.rosenbrock import rosenbrock
from src.functions.ackley import ackley

from src.utils.population import initialize_population
from src.algorithms.ep import evolutionary_programming
from src.algorithms.es import evolution_strategies
from src.algorithms.de import differential_evolution

FUNCTIONS = {
    "sphere": (sphere, -5.12, 5.12),
    "rosenbrock": (rosenbrock, -2.048, 2.048),
    "ackley": (ackley, -32.768, 32.768),
}

ALGORITHMS = {
    "EP": evolutionary_programming,
    "ES": evolution_strategies,
    "DE": differential_evolution,
}

POP_SIZE = 100
DIM = 10
MAX_EVAL = 20000


def run_with_tracking(func, bounds, algo, name):
    min_val, max_val = bounds

    pop = initialize_population(POP_SIZE, DIM, min_val, max_val)
    fitness = [func(ind) for ind in pop]

    history = []
    evals = 0

    while evals < MAX_EVAL:
        if name == "DE":
            pop, fitness = algo(pop, fitness, func, 1000)
        else:
            pop, fitness = algo(pop, fitness, func, 1000, 0.1)

        evals += 1000
        history.append(min(fitness))

    return history


def plot_convergence():
    for fname, (func, min_v, max_v) in FUNCTIONS.items():

        plt.figure()

        for aname, algo in ALGORITHMS.items():
            history = run_with_tracking(func, (min_v, max_v), algo, aname)
            plt.plot(history, label=aname)

        plt.title(f"{fname} convergence")
        plt.xlabel("Iterations (x1000 evals)")
        plt.ylabel("Best fitness")

        plt.legend()
        plt.savefig(f"results/plots/{fname}_convergence.png")
        plt.close()


if __name__ == "__main__":
    plot_convergence()