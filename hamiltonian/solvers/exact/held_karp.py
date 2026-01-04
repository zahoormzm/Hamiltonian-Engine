"""
Held-Karp algorithm for TSP using dynamic programming.

Optimal solver with O(n² * 2^n) time complexity.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("held_karp")
class HeldKarpSolver(Solver):
    """
    Held-Karp dynamic programming algorithm.
    
    Features:
    - Guaranteed optimal for TSP
    - Uses bitmask for subset representation
    - Suitable for n ≤ 20 (memory limited)
    
    Time complexity: O(n² * 2^n)
    Space complexity: O(n * 2^n)
    
    WARNING: Memory usage grows exponentially!
    For n=20, requires ~20MB
    For n=25, requires ~800MB
    """
    
    @property
    def name(self) -> str:
        return "Held-Karp"
    
    @property
    def description(self) -> str:
        return "Held-Karp DP algorithm for optimal TSP solutions"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("max_nodes", int, 20, min_value=1, max_value=25, description="Max nodes before refusing"),
        ]
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        n = len(nodes)
        
        max_nodes = self._params["max_nodes"]
        start_time = time.perf_counter()
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.OPTIMAL),
                status=SolverStatus.COMPLETED,
                runtime_seconds=0,
            )
        
        if n > max_nodes:
            self._emitter.emit(EventType.WARNING, {"message": f"Graph too large: {n} > {max_nodes}"})
            return SolverResult(
                solution=None,
                status=SolverStatus.FAILED,
                runtime_seconds=time.perf_counter() - start_time,
            )
        
        if n == 1:
            path = nodes if not problem.start_end.require_cycle else nodes + nodes
            return SolverResult(
                solution=PathSolution(path=path, cost=0, quality=SolutionQuality.OPTIMAL),
                status=SolverStatus.COMPLETED,
                runtime_seconds=time.perf_counter() - start_time,
            )
        
        # Create node index mapping
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        
        # Determine start node
        start_idx = 0
        if problem.start_end.fixed_start is not None:
            start_idx = node_to_idx.get(problem.start_end.fixed_start, 0)
        
        # Build distance matrix
        INF = float('inf')
        dist = [[INF] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j and graph.has_edge(nodes[i], nodes[j]):
                    dist[i][j] = graph.get_edge_weight(nodes[i], nodes[j])
        
        # DP table: dp[mask][i] = min cost to reach node i having visited nodes in mask
        dp: Dict[Tuple[int, int], float] = {}
        parent: Dict[Tuple[int, int], int] = {}
        
        # Initialize: start from start_idx
        dp[(1 << start_idx, start_idx)] = 0
        
        # Fill DP table
        for mask in range(1 << n):
            if not (mask & (1 << start_idx)):
                continue
            
            # Check timeout periodically
            if mask % 1000 == 0:
                if budget.is_exhausted(elapsed_seconds=time.perf_counter() - start_time):
                    break
            
            for last in range(n):
                if not (mask & (1 << last)):
                    continue
                
                current_cost = dp.get((mask, last), INF)
                if current_cost == INF:
                    continue
                
                # Try extending to each unvisited node
                for next_node in range(n):
                    if mask & (1 << next_node):
                        continue
                    
                    if dist[last][next_node] < INF:
                        new_mask = mask | (1 << next_node)
                        new_cost = current_cost + dist[last][next_node]
                        
                        if new_cost < dp.get((new_mask, next_node), INF):
                            dp[(new_mask, next_node)] = new_cost
                            parent[(new_mask, next_node)] = last
        
        # Find best complete tour
        full_mask = (1 << n) - 1
        best_cost = INF
        best_last = -1
        
        if problem.start_end.require_cycle:
            # Must return to start
            for last in range(n):
                if last == start_idx:
                    continue
                tour_cost = dp.get((full_mask, last), INF)
                if tour_cost < INF and dist[last][start_idx] < INF:
                    total = tour_cost + dist[last][start_idx]
                    if total < best_cost:
                        best_cost = total
                        best_last = last
        else:
            # Find best ending node
            valid_ends = set()
            if problem.start_end.fixed_end is not None:
                valid_ends.add(node_to_idx.get(problem.start_end.fixed_end))
            elif problem.start_end.end_nodes:
                valid_ends = {node_to_idx.get(e) for e in problem.start_end.end_nodes}
            else:
                valid_ends = set(range(n))
            
            for last in valid_ends:
                if last is not None:
                    cost = dp.get((full_mask, last), INF)
                    if cost < best_cost:
                        best_cost = cost
                        best_last = last
        
        # Reconstruct path
        if best_last == -1 or best_cost == INF:
            return SolverResult(
                solution=None,
                status=SolverStatus.COMPLETED,
                runtime_seconds=time.perf_counter() - start_time,
            )
        
        # Backtrack to find path
        path_indices = [best_last]
        mask = full_mask
        current = best_last
        
        while (mask, current) in parent:
            prev = parent[(mask, current)]
            path_indices.append(prev)
            mask ^= (1 << current)
            current = prev
        
        path_indices.reverse()
        path = [nodes[i] for i in path_indices]
        
        if problem.start_end.require_cycle:
            path.append(nodes[start_idx])
        
        solution = PathSolution(
            path=path,
            cost=best_cost,
            quality=SolutionQuality.OPTIMAL,
        )
        
        self._emitter.emit(EventType.SOLUTION_FOUND, {"cost": best_cost, "path_len": len(path)})
        
        return SolverResult(
            solution=solution,
            status=SolverStatus.COMPLETED,
            runtime_seconds=time.perf_counter() - start_time,
            nodes_expanded=len(dp),
            solutions_found=1,
        )
