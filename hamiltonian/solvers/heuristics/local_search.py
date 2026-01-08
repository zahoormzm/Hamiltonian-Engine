"""
Iterated Local Search solver for path problems.

Simple but effective metaheuristic combining local search with perturbation.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("ils")
@register_solver("iterated_local_search")
class IteratedLocalSearchSolver(Solver):
    """
    Iterated Local Search (ILS) for path problems.
    
    Features:
    - Simple and effective
    - 2-opt and 3-opt local search
    - Controlled perturbation
    - Adaptive perturbation strength
    
    Suitable for n ≤ 10000
    """
    
    @property
    def name(self) -> str:
        return "Iterated Local Search"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("perturbation_strength", int, 3, min_value=1, max_value=10),
            ParameterSpec("local_search_type", str, "2opt", choices=["2opt", "3opt"]),
            ParameterSpec("max_no_improve", int, 100, min_value=10),
            ParameterSpec("adaptive_perturbation", bool, True),
        ]
    
    def _create_initial_solution(self, nodes, graph, problem) -> List[NodeId]:
        """Nearest neighbor construction."""
        available = set(nodes)
        path = []
        
        if problem.start_end.fixed_start:
            current = problem.start_end.fixed_start
        else:
            current = self._rng.choice(list(available))
        
        path.append(current)
        available.remove(current)
        
        while available:
            neighbors = [(n, graph.get_edge_weight(current, n)) 
                        for n in graph.neighbors(current) if n in available]
            
            if neighbors:
                next_node = min(neighbors, key=lambda x: x[1])[0]
            else:
                next_node = self._rng.choice(list(available))
            
            path.append(next_node)
            available.remove(next_node)
            current = next_node
        
        return path
    
    def _compute_cost(self, path: List[NodeId], graph, problem) -> float:
        cost = 0.0
        for i in range(len(path) - 1):
            if graph.has_edge(path[i], path[i + 1]):
                cost += graph.get_edge_weight(path[i], path[i + 1])
            else:
                cost += 10000
        
        if problem.start_end.require_cycle:
            if graph.has_edge(path[-1], path[0]):
                cost += graph.get_edge_weight(path[-1], path[0])
            else:
                cost += 10000
        
        return cost
    
    def _local_search_2opt(self, path: List[NodeId], graph, problem) -> List[NodeId]:
        """2-opt local search until local optimum."""
        best_path = path.copy()
        best_cost = self._compute_cost(best_path, graph, problem)
        improved = True
        
        while improved:
            improved = False
            for i in range(1, len(best_path) - 2):
                for j in range(i + 2, len(best_path)):
                    new_path = best_path[:i] + list(reversed(best_path[i:j])) + best_path[j:]
                    new_cost = self._compute_cost(new_path, graph, problem)
                    
                    if new_cost < best_cost:
                        best_path = new_path
                        best_cost = new_cost
                        improved = True
                        break
                if improved:
                    break
        
        return best_path
    
    def _local_search_3opt(self, path: List[NodeId], graph, problem) -> List[NodeId]:
        """3-opt local search (limited for performance)."""
        # First do 2-opt
        best_path = self._local_search_2opt(path, graph, problem)
        best_cost = self._compute_cost(best_path, graph, problem)
        
        n = len(best_path)
        if n < 6:
            return best_path
        
        # Limited 3-opt moves
        improved = True
        max_iterations = 10
        iteration = 0
        
        while improved and iteration < max_iterations:
            improved = False
            iteration += 1
            
            for _ in range(min(100, n * 2)):
                i, j, k = sorted(self._rng.sample(range(n - 1), 3))
                if j <= i + 1 or k <= j + 1:
                    continue
                
                # Try different reconnections
                segments = [
                    best_path[:i + 1],
                    best_path[i + 1:j + 1],
                    best_path[j + 1:k + 1],
                    best_path[k + 1:]
                ]
                
                # Try one 3-opt variant
                new_path = segments[0] + list(reversed(segments[1])) + list(reversed(segments[2])) + segments[3]
                new_cost = self._compute_cost(new_path, graph, problem)
                
                if new_cost < best_cost:
                    best_path = new_path
                    best_cost = new_cost
                    improved = True
        
        return best_path
    
    def _perturb(self, path: List[NodeId], strength: int) -> List[NodeId]:
        """Perturb solution using double-bridge move and swaps."""
        new_path = path.copy()
        n = len(new_path)
        
        if n < 8:
            # Simple swaps for small paths
            for _ in range(strength):
                i, j = self._rng.sample(range(n), 2)
                new_path[i], new_path[j] = new_path[j], new_path[i]
            return new_path
        
        # Double-bridge move
        pos = sorted(self._rng.sample(range(1, n - 1), 4))
        a, b, c, d = pos
        
        new_path = (
            path[:a] + 
            path[c:d] + 
            path[b:c] + 
            path[a:b] + 
            path[d:]
        )
        
        # Additional random swaps based on strength
        for _ in range(strength - 1):
            i, j = self._rng.sample(range(len(new_path)), 2)
            new_path[i], new_path[j] = new_path[j], new_path[i]
        
        return new_path
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        n = len(nodes)
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.FEASIBLE),
                status=SolverStatus.COMPLETED, runtime_seconds=0,
            )
        
        perturbation_strength = self._params["perturbation_strength"]
        local_search_type = self._params["local_search_type"]
        max_no_improve = self._params["max_no_improve"]
        adaptive = self._params["adaptive_perturbation"]
        
        local_search = self._local_search_2opt if local_search_type == "2opt" else self._local_search_3opt
        
        start_time = time.perf_counter()
        
        # Initialize
        current = self._create_initial_solution(nodes, graph, problem)
        current = local_search(current, graph, problem)
        current_cost = self._compute_cost(current, graph, problem)
        
        best = current.copy()
        best_cost = current_cost
        
        iterations = 0
        no_improve = 0
        strength = perturbation_strength
        convergence = [(0.0, best_cost)]
        
        self._emitter.emit(EventType.SOLVER_START, {"initial_cost": current_cost})
        
        while True:
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, iterations=iterations):
                break
            
            iterations += 1
            self._emitter.set_iteration(iterations)
            
            # Perturb
            perturbed = self._perturb(current, strength)
            
            # Local search
            improved = local_search(perturbed, graph, problem)
            improved_cost = self._compute_cost(improved, graph, problem)
            
            # Acceptance criterion
            if improved_cost < current_cost:
                current = improved
                current_cost = improved_cost
                no_improve = 0
                
                if current_cost < best_cost:
                    best = current.copy()
                    best_cost = current_cost
                    convergence.append((elapsed, best_cost))
                    self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": best_cost})
                    
                    # Reduce perturbation on improvement
                    if adaptive:
                        strength = max(perturbation_strength, strength - 1)
            else:
                no_improve += 1
                
                # Increase perturbation on stagnation
                if adaptive and no_improve % 20 == 0:
                    strength = min(10, strength + 1)
            
            # Restart on prolonged stagnation
            if no_improve >= max_no_improve:
                current = self._create_initial_solution(nodes, graph, problem)
                current = local_search(current, graph, problem)
                current_cost = self._compute_cost(current, graph, problem)
                no_improve = 0
                strength = perturbation_strength
                self._emitter.emit(EventType.RESTART, {"reason": "stagnation"})
        
        # Build solution
        path = best
        if problem.start_end.require_cycle:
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
