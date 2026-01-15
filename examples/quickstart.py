"""
Hamilton Engine - Quick Start Examples
======================================

This file demonstrates the core features of the Hamilton Engine.
Run each section to explore the framework.
"""

# =============================================================================
# Example 1: Basic Graph Creation and Solving
# =============================================================================

from hamilton import create_graph, solve

# Create a random graph
print("=" * 60)
print("Example 1: Basic Solving")
print("=" * 60)

G = create_graph("erdos_renyi", n=15, p=0.5, seed=42)
print(f"Created graph: {G}")

# Solve using genetic algorithm
result = solve(G, solver="genetic", time_limit=5)

if result.success:
    print(f"✅ Found solution with cost: {result.solution.cost:.2f}")
    print(f"   Path length: {len(result.solution.path)}")
    print(f"   Runtime: {result.runtime_seconds:.3f}s")
else:
    print("❌ No solution found")


# =============================================================================
# Example 2: Compare Multiple Solvers
# =============================================================================

from hamilton import run_experiment

print("\n" + "=" * 60)
print("Example 2: Solver Comparison")
print("=" * 60)

# Create test graphs
graphs = [create_graph("hamiltonian", n=20, extra_edges=10, seed=i) for i in range(3)]

# Run comparison
results = run_experiment(
    graphs=graphs,
    solvers=["dfs", "genetic", "simulated_annealing"],
    trials=1,
    time_limit=10,
    verbose=True,
)


# =============================================================================
# Example 3: Different Problem Types
# =============================================================================

from hamilton.problem import HamiltonianCycle, TSP
from hamilton.solvers.base import SolverRegistry

print("\n" + "=" * 60)
print("Example 3: TSP Problem")
print("=" * 60)

# Create weighted complete graph
G = create_graph("complete", n=10, weighted=True, seed=42)

# Define TSP problem
problem = TSP(graph=G)
print(problem.summary())

# Solve with Held-Karp (optimal for small TSP)
solver = SolverRegistry.get("held_karp")
result = solver.solve(problem, budget=None)

if result.success:
    print(f"✅ Optimal TSP cost: {result.solution.cost:.2f}")


# =============================================================================
# Example 4: Graph Generators
# =============================================================================

from hamilton.graph import GraphGenerator

print("\n" + "=" * 60)
print("Example 4: Graph Generators")
print("=" * 60)

generators = [
    ("Erdős-Rényi", GraphGenerator.erdos_renyi(50, 0.3, seed=42)),
    ("Barabási-Albert", GraphGenerator.barabasi_albert(50, 3, seed=42)),
    ("Grid 7x7", GraphGenerator.grid(7, 7)),
    ("Geometric", GraphGenerator.geometric(50, 0.3, seed=42)),
    ("Cycle", GraphGenerator.cycle(50)),
]

for name, G in generators:
    print(f"  {name}: {G.num_nodes} nodes, {G.num_edges} edges, density={G.density():.3f}")


# =============================================================================
# Example 5: Custom Solver Parameters
# =============================================================================

print("\n" + "=" * 60)
print("Example 5: Custom Solver Parameters")
print("=" * 60)

from hamilton import Budget

G = create_graph("hamiltonian", n=30, extra_edges=15, seed=42)

# Genetic algorithm with custom parameters
solver = SolverRegistry.get("genetic")
solver.set_parameters(
    population_size=50,
    mutation_rate=0.2,
    crossover_rate=0.9,
)

from hamilton.problem import HamiltonianPath
problem = HamiltonianPath(graph=G)

result = solver.solve(problem, Budget(time_seconds=5))
print(f"GA Result: cost={result.solution.cost:.2f}, iterations={result.iterations}")


# =============================================================================
# Example 6: Event Streaming
# =============================================================================

print("\n" + "=" * 60)
print("Example 6: Event Streaming")
print("=" * 60)

from hamilton.core.events import EventType

G = create_graph("hamiltonian", n=15, extra_edges=5, seed=42)
problem = HamiltonianPath(graph=G)

improvements = []

def on_event(event):
    if event.event_type == EventType.SOLUTION_IMPROVED:
        improvements.append(event.data.get("cost"))
        print(f"  📈 Improved to: {event.data.get('cost'):.2f}")

solver = SolverRegistry.get("simulated_annealing")
solver.emitter.subscribe(event_type=EventType.SOLUTION_IMPROVED, callback=on_event)

result = solver.solve(problem, Budget(time_seconds=3))
print(f"Total improvements: {len(improvements)}")


print("\n" + "=" * 60)
print("✨ Examples Complete!")
print("=" * 60)
