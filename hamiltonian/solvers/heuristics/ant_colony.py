"""
Ant Colony Optimization solver for path problems.

Swarm intelligence approach using pheromone trails.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("ant_colony")
@register_solver("aco")
class AntColonySolver(Solver):
    """
    Ant Colony Optimization (ACO) for path problems.
    
    Features:
    - Pheromone-based probabilistic construction
    - Max-Min Ant System (MMAS) variant support
    - Local search integration
    
    Suitable for n ≤ 2000
    """
    
    @property
    def name(self) -> str:
        return "Ant Colony Optimization"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("n_ants", int, 20, min_value=1, max_value=1000),
            ParameterSpec("alpha", float, 1.0, min_value=0.0, max_value=5.0, description="Pheromone importance"),
            ParameterSpec("beta", float, 2.0, min_value=0.0, max_value=10.0, description="Heuristic importance"),
            ParameterSpec("evaporation", float, 0.1, min_value=0.0, max_value=1.0),
            ParameterSpec("q", float, 100.0, min_value=1.0, description="Pheromone deposit factor"),
            ParameterSpec("initial_pheromone", float, 1.0, min_value=0.01),
            ParameterSpec("use_local_search", bool, True),
        ]
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        n = len(nodes)
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.FEASIBLE),
                status=SolverStatus.COMPLETED, runtime_seconds=0,
            )
        
        n_ants = self._params["n_ants"]
        alpha = self._params["alpha"]
        beta = self._params["beta"]
        evaporation = self._params["evaporation"]
        q = self._params["q"]
        initial_pheromone = self._params["initial_pheromone"]
        use_local = self._params["use_local_search"]
        
        start_time = time.perf_counter()
        
        # Initialize pheromone matrix
        node_idx = {node: i for i, node in enumerate(nodes)}
        pheromone = [[initial_pheromone] * n for _ in range(n)]
        
        # Precompute heuristic info (1/distance)
        heuristic = [[0.0] * n for _ in range(n)]
        for i, ni in enumerate(nodes):
            for j, nj in enumerate(nodes):
                if i != j and graph.has_edge(ni, nj):
                    w = graph.get_edge_weight(ni, nj)
                    heuristic[i][j] = 1.0 / max(w, 0.001)
        
        best_solution: Optional[List[NodeId]] = None
        best_cost = float('inf')
        iterations = 0
        convergence = []
        
        while True:
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, iterations=iterations):
                break
            
            iterations += 1
            self._emitter.set_iteration(iterations)
            iteration_best = None
            iteration_best_cost = float('inf')
            
            # Each ant constructs a solution
            for ant in range(n_ants):
                path = self._construct_solution(
                    nodes, graph, problem, node_idx, pheromone, heuristic, alpha, beta
                )
                
                if path is None:
                    continue
                
                # Local search improvement
                if use_local and len(path) >= 4:
                    path = self._local_search_2opt(path, graph, problem)
                
                cost = self._compute_cost(path, graph, problem)
                
                if cost < iteration_best_cost:
                    iteration_best = path
                    iteration_best_cost = cost
                
                self._emitter.emit(EventType.ANT_COMPLETED, {"ant": ant, "cost": cost})
            
            # Update best
            if iteration_best and iteration_best_cost < best_cost:
                best_solution = iteration_best
                best_cost = iteration_best_cost
                convergence.append((elapsed, best_cost))
                self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": best_cost})
            
            # Evaporate pheromone
            for i in range(n):
                for j in range(n):
                    pheromone[i][j] *= (1.0 - evaporation)
                    pheromone[i][j] = max(pheromone[i][j], 0.001)
            
            # Deposit pheromone (best ant only - elitist strategy)
            if best_solution:
                deposit = q / best_cost
                for k in range(len(best_solution) - 1):
                    i = node_idx[best_solution[k]]
                    j = node_idx[best_solution[k + 1]]
                    pheromone[i][j] += deposit
                    if not graph.is_directed:
                        pheromone[j][i] += deposit
            
            self._emitter.emit(EventType.PHEROMONE_UPDATE, {"iteration": iterations})
        
        # Build result
        if best_solution is None:
            return SolverResult(solution=None, status=SolverStatus.COMPLETED,
                              runtime_seconds=time.perf_counter() - start_time)
        
        path = best_solution
        if problem.start_end.require_cycle and path[0] != path[-1]:
            path = path + [path[0]]
        
        solution = problem.create_solution(path)
        
        return SolverResult(
            solution=solution,
            status=SolverStatus.COMPLETED,
            runtime_seconds=time.perf_counter() - start_time,
            iterations=iterations,
            solutions_found=1,
            convergence_history=convergence,
        )
    
    def _construct_solution(self, nodes, graph, problem, node_idx, pheromone, heuristic, alpha, beta) -> Optional[List[NodeId]]:
        """Construct a solution using probabilistic selection."""
        n = len(nodes)
        available = set(range(n))
        
        # Start node
        if problem.start_end.fixed_start:
            start_idx = node_idx.get(problem.start_end.fixed_start, 0)
        else:
            start_idx = self._rng.choice(list(available))
        
        path_idx = [start_idx]
        available.remove(start_idx)
        
        while available:
            current = path_idx[-1]
            probabilities = []
            candidates = []
            
            for next_idx in available:
                if heuristic[current][next_idx] > 0:
                    tau = pheromone[current][next_idx] ** alpha
                    eta = heuristic[current][next_idx] ** beta
                    prob = tau * eta
                    probabilities.append(prob)
                    candidates.append(next_idx)
            
            if not candidates:
                # No connected nodes, pick random
                next_idx = self._rng.choice(list(available))
            else:
                # Roulette wheel selection
                total = sum(probabilities)
                if total == 0:
                    next_idx = self._rng.choice(candidates)
                else:
                    r = self._rng.random() * total
                    cumsum = 0
                    for i, prob in enumerate(probabilities):
                        cumsum += prob
                        if cumsum >= r:
                            next_idx = candidates[i]
                            break
                    else:
                        next_idx = candidates[-1]
            
            path_idx.append(next_idx)
            available.remove(next_idx)
        
        return [nodes[i] for i in path_idx]
    
    def _compute_cost(self, path: List[NodeId], graph, problem) -> float:
        cost = 0.0
        for i in range(len(path) - 1):
            if graph.has_edge(path[i], path[i + 1]):
                cost += graph.get_edge_weight(path[i], path[i + 1])
            else:
                cost += 10000
        
        if problem.start_end.require_cycle and path[0] != path[-1]:
            if graph.has_edge(path[-1], path[0]):
                cost += graph.get_edge_weight(path[-1], path[0])
            else:
                cost += 10000
        
        return cost
    
    def _local_search_2opt(self, path: List[NodeId], graph, problem) -> List[NodeId]:
        """Simple 2-opt local search."""
        improved = True
        best_path = path.copy()
        best_cost = self._compute_cost(best_path, graph, problem)
        
        while improved:
            improved = False
            for i in range(1, len(best_path) - 2):
                for j in range(i + 1, len(best_path)):
                    new_path = best_path[:i] + list(reversed(best_path[i:j + 1])) + best_path[j + 1:]
                    new_cost = self._compute_cost(new_path, graph, problem)
                    if new_cost < best_cost:
                        best_path = new_path
                        best_cost = new_cost
                        improved = True
                        break
                if improved:
                    break
        
        return best_path
