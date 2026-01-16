# 🔮 Hamilton Engine

<div align="center">

**A Modular Optimization Framework for Hamiltonian-Type Path Problems**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 🎯 Overview

Hamilton Engine is a comprehensive, extensible experimental framework for studying **Hamiltonian-type path problems** and related **NP-hard routing problems**. It provides:

- 🔷 **Multiple graph representations** (adjacency list, matrix, geometric, implicit)
- 🎲 **Rich graph generators** (Erdős–Rényi, Barabási–Albert, grid, geometric, and more)
- 🧩 **Generalized problem API** (Hamiltonian Path/Cycle, TSP, Orienteering, Prize-Collecting)
- ⚡ **Exact solvers** (DFS, Branch & Bound, Held-Karp DP)
- 🧬 **Heuristic solvers** (Genetic Algorithm, Simulated Annealing, Ant Colony, Tabu Search, ILS)
- 🚀 **Large-scale strategies** (Greedy, Beam Search, MCTS)
- 🔬 **Reproducible experiments** with statistical analysis
- 📊 **Visualization toolkit** for graphs, paths, and convergence

## 🚀 Quick Start

### Installation

```bash
pip install -e .
```

### Basic Usage

```python
from hamilton import create_graph, solve

# Create a random graph
G = create_graph("erdos_renyi", n=20, p=0.5, seed=42)

# Solve Hamiltonian path problem
result = solve(G, solver="genetic", time_limit=10)

if result.success:
    print(f"Found path with cost: {result.solution.cost}")
    print(f"Path: {result.solution.path}")
```

### Run an Experiment

```python
from hamilton import create_graph, run_experiment

# Create test graphs
graphs = [create_graph("erdos_renyi", n=30, p=0.4, seed=i) for i in range(5)]

# Compare solvers
results = run_experiment(
    graphs=graphs,
    solvers=["genetic", "simulated_annealing", "tabu"],
    problem_type="hamiltonian_path",
    trials=3,
    time_limit=30,
)

# Get the best solver
print(f"Best solver: {results.best_solver()}")
```

## 📖 Documentation

### Graph Creation

```python
from hamilton.graph import GraphGenerator, AdjacencyListGraph

# From generators
G = GraphGenerator.erdos_renyi(n=100, p=0.3, seed=42)
G = GraphGenerator.barabasi_albert(n=100, m=3, seed=42)
G = GraphGenerator.grid(rows=10, cols=10)
G = GraphGenerator.geometric(n=50, radius=0.3)

# Manual construction
G = AdjacencyListGraph()
G.add_node(0)
G.add_node(1)
G.add_edge(0, 1, weight=5.0)

# From files
from hamilton.graph import GraphIO
G = GraphIO.from_csv_file("edges.csv")
G = GraphIO.from_json_file("graph.json")
```

### Problem Types

```python
from hamilton.problem import HamiltonianPath, HamiltonianCycle, TSP, Orienteering

# Hamiltonian Path
problem = HamiltonianPath(graph=G, start=0, end=9)

# TSP (minimum cost Hamiltonian cycle)
problem = TSP(graph=G)

# Orienteering (maximize profit within budget)
problem = Orienteering(graph=G, profits={0: 10, 1: 5, 2: 8}, budget=100)
```

### Solvers

| Solver | Type | Best For | Parameters |
|--------|------|----------|------------|
| `dfs` | Exact | n ≤ 15 | `find_all`, `find_best` |
| `branch_bound` | Exact | n ≤ 20 | `bound_type`, `search_order` |
| `held_karp` | Exact | TSP, n ≤ 20 | `max_nodes` |
| `genetic` | Heuristic | n ≤ 1000 | `population_size`, `mutation_rate` |
| `simulated_annealing` | Heuristic | n ≤ 5000 | `initial_temp`, `cooling_rate` |
| `ant_colony` | Heuristic | n ≤ 2000 | `n_ants`, `alpha`, `beta` |
| `tabu` | Heuristic | n ≤ 5000 | `tabu_tenure` |
| `ils` | Heuristic | n ≤ 10000 | `perturbation_strength` |
| `greedy` | Fast | n ≤ 100000 | `construction`, `improve` |
| `beam_search` | Large-scale | n ≤ 50000 | `beam_width` |
| `mcts` | Large-scale | n ≤ 1000 | `exploration` |
| `adaptive` | Hybrid | Any | Auto-selects based on size |

### Visualization

```python
from hamilton.visualization import GraphVisualizer, ConvergencePlotter

# Plot graph with solution
viz = GraphVisualizer()
viz.plot(G, path=result.solution, title="Solution", save_path="solution.png")

# Plot convergence
plotter = ConvergencePlotter()
plotter.plot_single(result, save_path="convergence.png")
```

## 📁 Project Structure

```
hamilton/
├── hamilton/
│   ├── core/           # Types, events, config, logging
│   ├── graph/          # Graph representations and generators
│   ├── problem/        # Problem definitions and constraints
│   ├── solvers/        # Solver implementations
│   │   ├── exact/      # DFS, B&B, Held-Karp
│   │   ├── heuristics/ # GA, SA, ACO, Tabu, ILS
│   │   ├── large_scale/# Greedy, Beam, MCTS
│   │   └── hybrid/     # Adaptive solvers
│   ├── metrics/        # Collection and statistics
│   ├── experiments/    # Experiment framework
│   ├── visualization/  # Plotting and animation
│   └── api/            # High-level facade
├── examples/           # Usage examples
├── tests/              # Test suite
└── docs/               # Documentation
```

## ⚠️ Known Limitations

### Scaling Walls

| Solver | Max Practical Size | Issue |
|--------|-------------------|-------|
| Held-Karp | n ≤ 25 | O(n·2^n) memory |
| Branch & Bound | n ≤ 20 | Exponential time |
| MCTS | n ≤ 1000 | Tree memory |

### No Guarantee Cases

- **Heuristics may fail** to find a Hamiltonian path even when one exists
- **Sparse random graphs** often lack Hamiltonian paths
- **Success rate is a metric**, not a promise

### Pathological Graphs

- Disconnected graphs (no solution exists)
- Extremely sparse graphs (few valid paths)
- Adversarial degree distributions

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

<div align="center">
<i>Built for researchers and engineers studying hard optimization problems.</i>
</div>
