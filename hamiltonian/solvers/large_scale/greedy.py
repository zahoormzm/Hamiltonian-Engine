"""
Greedy construction solver with local improvement.

Fast and scalable approach for large graphs.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("greedy")
class GreedySolver(Solver):
    """
    Greedy construction with optional local improvement.
    
    Features:
    - Nearest neighbor construction
    - Optional 2-opt improvement
    - Multiple construction attempts
    - Very fast for large graphs
    
    Suitable for n ≤ 100000
    """
    
    @property
    def name(self) -> str:
        return "Greedy"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("construction", str, "nearest_neighbor", 
                         choices=["nearest_neighbor", "cheapest_insertion", "random"]),
            ParameterSpec("improve", bool, True),
            ParameterSpec("improve_iterations", int, 3, min_value=0, max_value=100),
            ParameterSpec("multi_start", int, 1, min_value=1, max_value=100),
        ]
    
    def _nearest_neighbor(self, nodes, graph, problem) -> List[NodeId]:
        """Nearest neighbor construction."""
        available = set(nodes)
        path = []
        
        if problem.start_end.fixed_start and problem.start_end.fixed_start in available:
            current = problem.start_end.fixed_start
        else:
            current = self._rng.choice(list(available))
        
        path.append(current)
        available.remove(current)
        
        while available:
            best_next = None
            best_cost = float('inf')
            
            for neighbor in graph.neighbors(current):
                if neighbor in available:
                    cost = graph.get_edge_weight(current, neighbor)
                    if cost < best_cost:
                        best_cost = cost
                        best_next = neighbor
            
            if best_next is None:
                best_next = self._rng.choice(list(available))
            
            path.append(best_next)
            available.remove(best_next)
            current = best_next
        
        return path
    
    def _cheapest_insertion(self, nodes, graph, problem) -> List[NodeId]:
        """Cheapest insertion construction."""
        if len(nodes) < 3:
            return list(nodes)
        
        # Start with 3 nodes
        if problem.start_end.fixed_start:
            tour = [problem.start_end.fixed_start]
            remaining = set(nodes) - {problem.start_end.fixed_start}
        else:
            tour = [nodes[0]]
            remaining = set(nodes[1:])
        
        # Add nearest node
        best = None
        best_cost = float('inf')
        for node in remaining:
            cost = graph.get_edge_weight(tour[0], node) if graph.has_edge(tour[0], node) else float('inf')
            if cost < best_cost:
                best_cost = cost
                best = node
        
        if best:
            tour.append(best)
            remaining.remove(best)
        
        # Insert remaining nodes
        while remaining:
            best_insert = None
            best_pos = 0
            best_increase = float('inf')
            
            for node in remaining:
                for i in range(len(tour)):
                    j = (i + 1) % len(tour) if len(tour) > 1 else 0
                    
                    cost_before = graph.get_edge_weight(tour[i], tour[j]) if j < len(tour) else 0
                    cost_after = (
                        graph.get_edge_weight(tour[i], node) +
                        (graph.get_edge_weight(node, tour[j]) if j < len(tour) else 0)
                    )
                    
                    increase = cost_after - cost_before
                    if increase < best_increase:
                        best_increase = increase
                        best_insert = node
                        best_pos = i + 1
            
            if best_insert:
                tour.insert(best_pos, best_insert)
                remaining.remove(best_insert)
            else:
                # Fallback: add random node
                node = self._rng.choice(list(remaining))
                tour.append(node)
                remaining.remove(node)
        
        return tour
    
    def _improve_2opt(self, path: List[NodeId], graph, problem, max_iters: int) -> List[NodeId]:
        """2-opt improvement."""
        best = path.copy()
        n = len(best)
        
        for _ in range(max_iters):
            improved = False
            for i in range(1, n - 2):
                for j in range(i + 2, n):
                    # Calculate improvement
                    before = (graph.get_edge_weight(best[i-1], best[i]) +
                             graph.get_edge_weight(best[j-1], best[j] if j < n else best[0]))
                    after = (graph.get_edge_weight(best[i-1], best[j-1]) +
                            graph.get_edge_weight(best[i], best[j] if j < n else best[0]))
                    
                    if after < before:
                        best[i:j] = reversed(best[i:j])
                        improved = True
            
            if not improved:
                break
        
        return best
    
    def _compute_cost(self, path: List[NodeId], graph, problem) -> float:
        cost = 0.0
        for i in range(len(path) - 1):
            cost += graph.get_edge_weight(path[i], path[i + 1]) if graph.has_edge(path[i], path[i + 1]) else 10000
        
        if problem.start_end.require_cycle:
            cost += graph.get_edge_weight(path[-1], path[0]) if graph.has_edge(path[-1], path[0]) else 10000
        
        return cost
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        
        if not nodes:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.FEASIBLE),
                status=SolverStatus.COMPLETED, runtime_seconds=0,
            )
        
        construction = self._params["construction"]
        improve = self._params["improve"]
        improve_iters = self._params["improve_iterations"]
        multi_start = self._params["multi_start"]
        
        start_time = time.perf_counter()
        best_path = None
        best_cost = float('inf')
        convergence = []
        
        for attempt in range(multi_start):
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed):
                break
            
            # Construction
            if construction == "nearest_neighbor":
                path = self._nearest_neighbor(nodes, graph, problem)
            elif construction == "cheapest_insertion":
                path = self._cheapest_insertion(nodes, graph, problem)
            else:
                path = nodes.copy()
                self._rng.shuffle(path)
            
            # Improvement
            if improve:
                path = self._improve_2opt(path, graph, problem, improve_iters)
            
            cost = self._compute_cost(path, graph, problem)
            
            if cost < best_cost:
                best_path = path
                best_cost = cost
                convergence.append((elapsed, cost))
                self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": cost, "attempt": attempt})
        
        # Build solution
        path = best_path or nodes
        if problem.start_end.require_cycle:
            path = path + [path[0]]
        
        solution = problem.create_solution(path)
        
        return SolverResult(
            solution=solution,
            status=SolverStatus.COMPLETED,
            runtime_seconds=time.perf_counter() - start_time,
            iterations=multi_start,
            solutions_found=1,
            convergence_history=convergence,
        )
