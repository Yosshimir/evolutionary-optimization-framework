def rosenbrock(x):
    result = 0
    for i in range(len(x)-1):
        result += 100*((x[i]**2 - x[i+1])**2) + (1-x[i])**2
    return result