import numpy as np

def gaussian_mutation(individual, sd):
    return list(np.array(individual) + np.random.normal(0, sd, len(individual)))