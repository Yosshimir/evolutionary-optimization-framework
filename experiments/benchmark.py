import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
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

RUNS = 5
POP_SIZE = 100
DIM = 10
MAX_EVAL = 20000


def run_experiment(func, bounds, algo):
    min_val, max_val = bounds
    results = []
    for i in range(RUNS):
        pop = initialize_population(POP_SIZE, DIM, min_val, max_val)
        fitness = [func(ind) for ind in pop]

        pop, fitness = algo(pop, fitness, func, MAX_EVAL, 0.1)
        print(f"[{i+1}/{RUNS}] {algo.__name__}")
        results.append(min(fitness))

    return np.mean(results), np.std(results)


def main():
    rows = []

    for fname, (func, min_v, max_v) in FUNCTIONS.items():
        for aname, algo in ALGORITHMS.items():

            mean, std = run_experiment(func, (min_v, max_v), algo)

            rows.append({
                "Function": fname,
                "Algorithm": aname,
                "Mean": mean,
                "Std": std
            })

            print(f"{fname} - {aname}: mean={mean:.4f}, std={std:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv("results/results.csv", index=False)

    plot_results(df)


def plot_results(df):
    for func in df["Function"].unique():
        subset = df[df["Function"] == func]

        plt.figure()
        plt.bar(subset["Algorithm"], subset["Mean"])
        plt.title(f"{func} optimization comparison")
        plt.ylabel("Best fitness (lower is better)")

        plt.savefig(f"results/plots/{func}.png")
        plt.close()


if __name__ == "__main__":
    main()