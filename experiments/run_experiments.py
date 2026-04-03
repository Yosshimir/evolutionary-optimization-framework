import argparse
import numpy as np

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
    "ackley": (ackley, -32.768, 32.768)
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--function", required=True)
    parser.add_argument("--algorithm", required=True, choices=["ep", "es", "de"])
    args = parser.parse_args()

    func, min_val, max_val = FUNCTIONS[args.function]

    pop = initialize_population(100, 10, min_val, max_val)
    fitness = [func(ind) for ind in pop]

    if args.algorithm == "ep":
        pop, fitness = evolutionary_programming(pop, fitness, func, 100000, 0.1)

    elif args.algorithm == "es":
        pop, fitness = evolution_strategies(pop, fitness, func, 100000, 0.1)

    elif args.algorithm == "de":
        pop, fitness = differential_evolution(pop, fitness, func, 100000)


    print("Best fitness:", min(fitness))

if __name__ == "__main__":
    main()