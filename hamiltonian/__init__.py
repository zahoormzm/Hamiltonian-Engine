"""
Hamilton Engine

A framework for messing with Hamiltonian path problems and other NP-hard
graph optimization stuff. Built this for experimenting with different
solvers and comparing their performance.

Features:
- Multiple graph representations (adjacency list, matrix, geometric)
- Graph generators for testing
- Problem API for Hamilton Path/Cycle, TSP, Orienteering etc
- Exact solvers: DFS, Branch & Bound, Held-Karp
- Heuristics: GA, SA, ACO, Tabu, ILS
- Large-scale: Greedy, Beam Search, MCTS
- Experiment framework
- Basic visualization

Example:
    >>> from hamilton import create_graph, solve
    >>> G = create_graph("erdos_renyi", n=20, p=0.5, seed=42)
    >>> result = solve(G, solver="genetic", time_limit=10)
    >>> print(result.solution.cost)

For experiments:
    >>> from hamilton import run_experiment
    >>> results = run_experiment(graphs, ["genetic", "sa"], trials=5)
    >>> print(results.best_solver())
"""

__version__ = "0.1.0"
__author__ = "Hamilton Engine Contributors"

# Core types
from hamilton.core.types import (
    NodeId,
    EdgeId,
    Weight,
    Position,
    GraphType,
    SolverStatus,
    SolutionQuality,
    NodeData,
    EdgeData,
    PathSolution,
    SolverResult,
    Budget,
)

# Events
from hamilton.core.events import Event, EventType, EventEmitter

# Config
from hamilton.core.config import Config, get_config

# Graph stuff
from hamilton.graph.base import GraphBase
from hamilton.graph.adjacency_list import AdjacencyListGraph
from hamilton.graph.adjacency_matrix import AdjacencyMatrixGraph
from hamilton.graph.geometric import GeometricGraph
from hamilton.graph.implicit import ImplicitGraph
from hamilton.graph.generators import GraphGenerator
from hamilton.graph.io import GraphIO

# Problem types
from hamilton.problem.base import PathProblem
from hamilton.problem.constraints import Coverage, RevisitPolicy, StartEndConstraint
from hamilton.problem.objectives import ObjectiveFunction, ObjectiveType
from hamilton.problem.registry import (
    HamiltonianPath,
    HamiltonianCycle,
    TSP,
    Orienteering,
    PrizeCollecting,
    ProblemRegistry,
)

# Solvers
from hamilton.solvers.base import Solver, SolverRegistry

# High-level API
from hamilton.api.facade import (
    create_graph,
    solve,
    run_experiment,
    list_solvers,
    list_problems,
    list_generators,
)

# Register all the built-in solvers
from hamilton.solvers.exact import DFSSolver, BranchAndBoundSolver, HeldKarpSolver
from hamilton.solvers.heuristics import (
    GeneticSolver,
    SimulatedAnnealingSolver,
    AntColonySolver,
    TabuSearchSolver,
    IteratedLocalSearchSolver,
)
from hamilton.solvers.large_scale import GreedySolver, BeamSearchSolver, MCTSSolver
from hamilton.solvers.hybrid import AdaptiveSolver

__all__ = [
    # Version
    "__version__",
    "__author__",
    # Core types
    "NodeId",
    "EdgeId",
    "Weight",
    "Position",
    "GraphType",
    "SolverStatus",
    "SolutionQuality",
    "NodeData",
    "EdgeData",
    "PathSolution",
    "SolverResult",
    "Budget",
    # Events
    "Event",
    "EventType",
    "EventEmitter",
    # Config
    "Config",
    "get_config",
    # Graph
    "GraphBase",
    "AdjacencyListGraph",
    "AdjacencyMatrixGraph",
    "GeometricGraph",
    "ImplicitGraph",
    "GraphGenerator",
    "GraphIO",
    # Problems
    "PathProblem",
    "Coverage",
    "RevisitPolicy",
    "StartEndConstraint",
    "ObjectiveFunction",
    "ObjectiveType",
    "HamiltonianPath",
    "HamiltonianCycle",
    "TSP",
    "Orienteering",
    "PrizeCollecting",
    "ProblemRegistry",
    # Solvers
    "Solver",
    "SolverRegistry",
    # High-level API
    "create_graph",
    "solve",
    "run_experiment",
    "list_solvers",
    "list_problems",
    "list_generators",
]
