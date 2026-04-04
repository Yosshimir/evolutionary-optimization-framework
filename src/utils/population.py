import numpy as np

def initialize_population(size, dim, min_val, max_val):
    return [list(np.random.uniform(min_val, max_val, dim)) for _ in range(size)]