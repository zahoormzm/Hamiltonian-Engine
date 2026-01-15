"""
High-level API facade for the Hamilton engine.

This module provides a simplified, user-friendly API for common operations.
"""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Union

from hamilton.core.types import Budget, SolverResult
from hamilton.core.events import Event, EventEmitter
from hamilton.graph.base import GraphBase
from hamilton.graph.adjacency_list import AdjacencyListGraph
from hamilton.graph.generators import GraphGenerator
from hamilton.graph.io import GraphIO
from hamilton.problem.base import PathProblem
from hamilton.problem.registry import ProblemRegistry
from hamilton.solvers.base import Solver, SolverRegistry
from hamilton.experiments.experiment import Experiment, ExperimentConfig
from hamilton.experiments.runner import ExperimentRunner, ExperimentResults


def create_graph(
    generator: str = "erdos_renyi",
    n: Optional[int] = None,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> GraphBase:
    """
    Create a graph using a generator.
    
    Args:
        generator: Generator name ('erdos_renyi', 'barabasi_albert', 'grid', 'complete', etc.)
        n: Number of nodes
        seed: Random seed for reproducibility
        **kwargs: Generator-specific parameters
        
    Returns:
        Generated graph
        
    Examples:
        >>> G = create_graph("erdos_renyi", n=50, p=0.3, seed=42)
        >>> G = create_graph("grid", rows=5, cols=5)
        >>> G = create_graph("complete", n=10)
    """
    if n is not None:
        kwargs["n"] = n
    if seed is not None:
        kwargs["seed"] = seed
    
    return GraphGenerator.from_spec(generator, **kwargs)


def mutate_graph(
    graph: GraphBase,
    operation: str,
    **kwargs: Any,
) -> GraphBase:
    """
    Apply a mutation to a graph.
    
    Args:
        graph: Input graph
        operation: Mutation type ('add_node', 'remove_node', 'add_edge', 'remove_edge')
        **kwargs: Operation-specific parameters
        
    Returns:
        Mutated graph (may be same object for in-place mutations)
    """
    if operation == "add_node":
        return graph.add_node(kwargs["node"], **{k: v for k, v in kwargs.items() if k != "node"})
    elif operation == "remove_node":
        return graph.remove_node(kwargs["node"])
    elif operation == "add_edge":
        return graph.add_edge(kwargs["source"], kwargs["target"], kwargs.get("weight", 1.0))
    elif operation == "remove_edge":
        return graph.remove_edge(kwargs["source"], kwargs["target"])
    elif operation == "add_random_edges":
        import random
        nodes = list(graph.nodes())
        for _ in range(kwargs.get("count", 1)):
            u, v = random.sample(nodes, 2)
            if not graph.has_edge(u, v):
                graph.add_edge(u, v)
        return graph
    else:
        raise ValueError(f"Unknown operation: {operation}")


def register_solver(name: str, solver_class: type) -> None:
    """
    Register a custom solver.
    
    Args:
        name: Solver name for lookup
        solver_class: Solver class (must inherit from Solver)
    """
    SolverRegistry.register(name, solver_class)


def run_experiment(
    graphs: Union[List[GraphBase], GraphBase],
    solvers: List[str],
    problem_type: str = "hamiltonian_path",
    trials: int = 1,
    time_limit: float = 60.0,
    seed: Optional[int] = None,
    name: str = "experiment",
    verbose: bool = True,
    **problem_kwargs: Any,
) -> ExperimentResults:
    """
    Run an experiment comparing solvers on graphs.
    
    Args:
        graphs: Graph or list of graphs to test
        solvers: List of solver names
        problem_type: Problem type ('hamiltonian_path', 'tsp', etc.)
        trials: Number of trials per graph
        time_limit: Time budget per solver run (seconds)
        seed: Random seed
        name: Experiment name
        verbose: Print progress
        **problem_kwargs: Problem-specific parameters
        
    Returns:
        ExperimentResults with statistics and comparison
        
    Examples:
        >>> G = create_graph("erdos_renyi", n=20, p=0.5)
        >>> results = run_experiment([G], ["genetic", "sa"], trials=5)
        >>> print(results.best_solver())
    """
    if isinstance(graphs, GraphBase):
        graphs = [graphs]
    
    config = ExperimentConfig(
        trials=trials,
        random_seed=seed,
        save_artifacts=False,
    )
    
    experiment = Experiment(
        name=name,
        graphs=graphs,
        solvers=solvers,
        problem_type=problem_type,
        problem_kwargs=problem_kwargs,
        budget=Budget(time_seconds=time_limit),
        config=config,
    )
    
    runner = ExperimentRunner(verbose=verbose)
    return runner.run(experiment)


def stream_events(
    solver: Union[str, Solver],
    problem: PathProblem,
    budget: Budget,
    callback: Callable[[Event], None],
) -> SolverResult:
    """
    Run a solver with real-time event streaming.
    
    Args:
        solver: Solver name or instance
        problem: Problem to solve
        budget: Resource budget
        callback: Function called for each event
        
    Returns:
        Solver result
    """
    if isinstance(solver, str):
        solver = SolverRegistry.get(solver)
    
    solver.emitter.subscribe(callback=callback)
    return solver.solve(problem, budget)


def fetch_results(experiment_id: str, artifact_dir: str = "./experiments/artifacts") -> Optional[Dict[str, Any]]:
    """
    Fetch stored experiment results.
    
    Args:
        experiment_id: Experiment identifier
        artifact_dir: Directory where artifacts are stored
        
    Returns:
        Results dictionary or None if not found
    """
    from hamilton.experiments.artifacts import ArtifactStore
    
    store = ArtifactStore(artifact_dir)
    return store.load_results(experiment_id)


# Convenience functions

def solve(
    graph: GraphBase,
    solver: str = "adaptive",
    problem_type: str = "hamiltonian_path",
    time_limit: float = 60.0,
    **kwargs: Any,
) -> SolverResult:
    """
    Solve a path problem on a graph.
    
    This is the simplest entry point for solving problems.
    
    Args:
        graph: Input graph
        solver: Solver name
        problem_type: Problem type
        time_limit: Time budget (seconds)
        **kwargs: Problem and solver parameters
        
    Returns:
        SolverResult with solution and statistics
        
    Examples:
        >>> G = create_graph("complete", n=10, weighted=True)
        >>> result = solve(G, solver="held_karp", problem_type="tsp")
        >>> print(result.solution.cost)
    """
    problem = ProblemRegistry.create(problem_type, graph, **kwargs)
    solver_instance = SolverRegistry.get(solver)
    return solver_instance.solve(problem, Budget(time_seconds=time_limit))


def list_solvers() -> List[str]:
    """List available solvers."""
    return SolverRegistry.list_solvers()


def list_problems() -> List[str]:
    """List available problem types."""
    return ProblemRegistry.list_problems()


def list_generators() -> List[str]:
    """List available graph generators."""
    return [
        "complete", "cycle", "path", "grid", "star", "wheel",
        "erdos_renyi", "barabasi_albert", "watts_strogatz",
        "geometric", "bipartite", "regular", "hamiltonian",
    ]
