import numpy as np

def ackley(x):
    x = np.array(x)
    n = len(x)
    return -20*np.exp(-0.2*np.sqrt(np.sum(x**2)/n)) \
           - np.exp(np.sum(np.cos(2*np.pi*x))/n) + np.e + 20