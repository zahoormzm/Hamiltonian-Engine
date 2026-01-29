# Hamilton Engine

An optimization framework I built for experimenting with Hamiltonian path problems and similar NP-hard stuff like TSP.

## What is this?

Basically this is a framework for messing around with graph algorithms - specifically stuff like finding Hamiltonian paths/cycles, solving TSP, etc. I needed something modular for my experiments so I could easily swap out different solvers and compare them.

**What's included:**
- Different graph representations (adjacency list, matrix, geometric)
- A bunch of graph generators (random graphs, grids, scale-free networks...)
- Exact solvers like DFS and dynamic programming (Held-Karp)
- Metaheuristics: genetic algorithm, simulated annealing, ant colony, tabu search
- Some large-scale approaches for bigger graphs (greedy, beam search, MCTS)
- Basic visualization for debugging

## Getting Started

### Install

```bash
pip install -e .
```

### Quick example

```python
from hamilton import create_graph, solve

# make a random graph
G = create_graph("erdos_renyi", n=20, p=0.5, seed=42)

# try to find a hamiltonian path with GA
result = solve(G, solver="genetic", time_limit=10)

if result.success:
    print(f"Found path with cost: {result.solution.cost}")
    print(f"Path: {result.solution.path}")
```

### Comparing solvers

```python
from hamilton import create_graph, run_experiment

graphs = [create_graph("erdos_renyi", n=30, p=0.4, seed=i) for i in range(5)]

results = run_experiment(
    graphs=graphs,
    solvers=["genetic", "simulated_annealing", "tabu"],
    problem_type="hamiltonian_path",
    trials=3,
    time_limit=30,
)

print(f"Best solver: {results.best_solver()}")
```

## Usage

### Creating graphs

```python
from hamilton.graph import GraphGenerator, AdjacencyListGraph

# random graphs
G = GraphGenerator.erdos_renyi(n=100, p=0.3, seed=42)
G = GraphGenerator.barabasi_albert(n=100, m=3, seed=42)
G = GraphGenerator.grid(rows=10, cols=10)
G = GraphGenerator.geometric(n=50, radius=0.3)

# or build manually
G = AdjacencyListGraph()
G.add_node(0)
G.add_node(1)
G.add_edge(0, 1, weight=5.0)

# load from file
from hamilton.graph import GraphIO
G = GraphIO.from_csv_file("edges.csv")
```

### Problem types

```python
from hamilton.problem import HamiltonianPath, HamiltonianCycle, TSP, Orienteering

# standard hamiltonian path
problem = HamiltonianPath(graph=G, start=0, end=9)

# TSP (minimize total distance)
problem = TSP(graph=G)

# orienteering (maximize profit within budget)
problem = Orienteering(graph=G, profits={0: 10, 1: 5, 2: 8}, budget=100)
```

### Available solvers

| Solver | Type | Good for | Notes |
|--------|------|----------|-------|
| `dfs` | Exact | n ≤ 15 | brute force, finds all paths if you want |
| `branch_bound` | Exact | n ≤ 20 | prunes bad branches |
| `held_karp` | Exact | TSP, n ≤ 20 | DP approach, O(n²2ⁿ) |
| `genetic` | Heuristic | n ≤ 1000 | population-based, pretty reliable |
| `simulated_annealing` | Heuristic | n ≤ 5000 | good for large instances |
| `ant_colony` | Heuristic | n ≤ 2000 | pheromone-based |
| `tabu` | Heuristic | n ≤ 5000 | avoids cycling back |
| `ils` | Heuristic | n ≤ 10000 | iterated local search |
| `greedy` | Fast | n ≤ 100000 | quick but not great quality |
| `beam_search` | Large-scale | n ≤ 50000 | keeps top k candidates |
| `mcts` | Large-scale | n ≤ 1000 | monte carlo tree search |
| `adaptive` | Hybrid | Any | picks solver based on graph size |

### Plotting

```python
from hamilton.visualization import GraphVisualizer, ConvergencePlotter

viz = GraphVisualizer()
viz.plot(G, path=result.solution, title="Solution", save_path="solution.png")

# see how the solver converged
plotter = ConvergencePlotter()
plotter.plot_single(result, save_path="convergence.png")
```

## Project structure

```
hamilton/
├── hamilton/
│   ├── core/           # types, events, config
│   ├── graph/          # graph classes and generators
│   ├── problem/        # problem definitions
│   ├── solvers/        # all the solver implementations
│   │   ├── exact/      # DFS, B&B, Held-Karp
│   │   ├── heuristics/ # GA, SA, ACO, Tabu, ILS
│   │   ├── large_scale/# Greedy, Beam, MCTS
│   │   └── hybrid/     # adaptive solver
│   ├── metrics/        # performance tracking
│   ├── experiments/    # experiment runner
│   ├── visualization/  # plotting stuff
│   └── api/            # high-level functions
├── examples/
└── tests/
```

## Limitations

Yeah there are some issues I haven't fixed yet:

**Size limits:**
- Held-Karp blows up memory around n=25 (it's O(n·2^n) space)
- Branch and bound gets slow past n=20
- MCTS uses a lot of memory for the tree

**Heuristics aren't guaranteed:**
- They might not find a path even if one exists
- Random sparse graphs often don't have Hamiltonian paths anyway
- Success rate varies a lot depending on graph structure

**Other stuff:**
- Disconnected graphs obviously won't work
- Very sparse graphs are hard
- Some edge cases probably aren't handled well

## Contributing

Feel free to open issues or PRs if you find bugs or want to add stuff.

## License

MIT - see [LICENSE](LICENSE)

---

Built for experimenting with NP-hard optimization problems.
