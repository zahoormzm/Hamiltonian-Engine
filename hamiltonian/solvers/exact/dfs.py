"""
DFS solver with pruning for Hamiltonian path problems.

Simple backtracking solver, useful for small graphs and ground truth.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("dfs")
class DFSSolver(Solver):
    """
    Depth-First Search solver with backtracking.
    
    Features:
    - Systematic exploration of all paths
    - Optional early termination on first solution
    - Pruning based on remaining nodes
    - Suitable for n ≤ 15
    
    Time complexity: O(n!) worst case
    Space complexity: O(n)
    """
    
    @property
    def name(self) -> str:
        return "DFS"
    
    @property
    def description(self) -> str:
        return "Depth-First Search with backtracking and pruning"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("find_all", bool, False, description="Find all solutions vs first only"),
            ParameterSpec("find_best", bool, True, description="Continue searching for better solutions"),
            ParameterSpec("max_solutions", int, 1000, min_value=1, description="Max solutions to store"),
        ]
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        n = len(nodes)
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.OPTIMAL),
                status=SolverStatus.COMPLETED,
                runtime_seconds=0,
            )
        
        find_all = self._params["find_all"]
        find_best = self._params["find_best"]
        max_solutions = self._params["max_solutions"]
        
        best_solution: Optional[PathSolution] = None
        best_cost = float('inf')
        all_solutions: List[PathSolution] = []
        nodes_expanded = 0
        backtracks = 0
        start_time = time.perf_counter()
        
        # Determine valid start nodes
        if problem.start_end.fixed_start is not None:
            start_nodes = [problem.start_end.fixed_start]
        elif problem.start_end.start_nodes:
            start_nodes = list(problem.start_end.start_nodes)
        else:
            start_nodes = nodes
        
        def dfs(path: List[NodeId], visited: Set[NodeId], current_cost: float) -> bool:
            nonlocal best_solution, best_cost, nodes_expanded, backtracks, all_solutions
            
            # Check budget
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, nodes=nodes_expanded):
                return True  # Stop flag
            
            nodes_expanded += 1
            self._emitter.emit(EventType.NODE_EXPANDED, {"node": path[-1], "depth": len(path)})
            
            # Check if we have a complete path
            if len(path) == n:
                # Check end constraint
                if problem.start_end.require_cycle:
                    if graph.has_edge(path[-1], path[0]):
                        cycle_cost = current_cost + graph.get_edge_weight(path[-1], path[0])
                        full_path = path + [path[0]]
                        solution = PathSolution(path=full_path, cost=cycle_cost, quality=SolutionQuality.OPTIMAL)
                        
                        if cycle_cost < best_cost:
                            best_cost = cycle_cost
                            best_solution = solution
                            self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": cycle_cost})
                        
                        if find_all and len(all_solutions) < max_solutions:
                            all_solutions.append(solution)
                        
                        if not find_all and not find_best:
                            return True
                else:
                    # Check valid end
                    if problem.start_end.is_valid_end(path[-1], path[0]):
                        solution = PathSolution(path=path.copy(), cost=current_cost, quality=SolutionQuality.OPTIMAL)
                        
                        if current_cost < best_cost:
                            best_cost = current_cost
                            best_solution = solution
                            self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": current_cost})
                        
                        if find_all and len(all_solutions) < max_solutions:
                            all_solutions.append(solution)
                        
                        if not find_all and not find_best:
                            return True
                
                return False
            
            # Pruning: if current cost already exceeds best, skip
            if find_best and current_cost >= best_cost:
                self._emitter.emit(EventType.NODE_PRUNED, {"reason": "cost_bound"})
                return False
            
            # Explore neighbors
            current = path[-1]
            for neighbor in graph.neighbors(current):
                if neighbor not in visited:
                    edge_cost = graph.get_edge_weight(current, neighbor)
                    
                    path.append(neighbor)
                    visited.add(neighbor)
                    
                    if dfs(path, visited, current_cost + edge_cost):
                        return True
                    
                    path.pop()
                    visited.remove(neighbor)
                    backtracks += 1
                    self._emitter.emit(EventType.BACKTRACK, {"from": neighbor})
            
            return False
        
        # Try each valid start node
        for start in start_nodes:
            if budget.is_exhausted(elapsed_seconds=time.perf_counter() - start_time):
                break
            
            path = [start]
            visited = {start}
            
            if dfs(path, visited, 0.0):
                break
        
        # Determine status
        elapsed = time.perf_counter() - start_time
        if budget.is_exhausted(elapsed_seconds=elapsed, nodes=nodes_expanded):
            status = SolverStatus.TIMEOUT
        else:
            status = SolverStatus.COMPLETED
        
        return SolverResult(
            solution=best_solution,
            status=status,
            runtime_seconds=elapsed,
            nodes_expanded=nodes_expanded,
            solutions_found=len(all_solutions) if find_all else (1 if best_solution else 0),
            convergence_history=[(elapsed, best_cost)] if best_solution else [],
        )
