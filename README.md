# Evolutionary Optimization Framework

A modular Python framework for implementing and comparing evolutionary optimization algorithms on standard benchmark functions.

This project focuses on analyzing the performance of different evolutionary approaches through controlled experiments and statistical evaluation.

---

## Algorithms Implemented

- Evolutionary Programming (EP)
- Evolution Strategies (ES)
- Differential Evolution (DE)

---

## Benchmark Functions

- Sphere (Unimodal)
- Rosenbrock (Non-convex)
- Ackley (Multimodal)

---

## Objective

Evaluate and compare optimization performance across multiple algorithms using:

- Multiple independent runs
- Statistical metrics (mean, standard deviation)
- Convergence behavior analysis

---

## Results Summary

### Key Findings

- Differential Evolution (DE) consistently achieved the best performance across all benchmark functions.
- Evolution Strategies (ES) improved over Evolutionary Programming (EP), but remained less efficient than DE.
- EP showed slower convergence and poorer final fitness values.

### Performance Comparison

| Function     | Best Algorithm |
|-------------|---------------|
| Sphere      | DE            |
| Rosenbrock  | DE            |
| Ackley      | DE            |

---

##  Visualization

### Fitness Comparison

![Sphere](results/plots/sphere.png)
![Rosenbrock](results/plots/rosenbrock.png)
![Ackley](results/plots/ackley.png)

---

### Convergence Analysis

These plots show how each algorithm improves over iterations:

![Sphere Convergence](results/plots/sphere_convergence.png)
![Rosenbrock Convergence](results/plots/rosenbrock_convergence.png)
![Ackley Convergence](results/plots/ackley_convergence.png)

---

## How to Run

```bash
pip install -r requirements.txt
python experiments/benchmark.py
```

## Insights
Differential Evolution outperforms other methods due to its vector-based mutation strategy, which enables more efficient exploration of the search space and faster convergence.

## Author
Yosshio Del Angel Zapata