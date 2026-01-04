"""
Branch and Bound solver for optimal Hamiltonian paths.

Uses lower bounds to prune the search space effectively.
"""

from __future__ import annotations
import time
import heapq
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@dataclass(order=True)
class BBNode:
    """Branch and Bound search node."""
    lower_bound: float
    path: List[NodeId] = field(compare=False)
    visited: Set[NodeId] = field(compare=False)
    cost: float = field(compare=False)


@register_solver("branch_bound")
class BranchAndBoundSolver(Solver):
    """
    Branch and Bound solver for optimal solutions.
    
    Features:
    - Lower bound pruning using MST heuristic
    - Best-first search with priority queue
    - Guaranteed optimal solution if completed
    - Suitable for n ≤ 20
    
    Time complexity: O(2^n) typical, O(n!) worst
    Space complexity: O(n * 2^n)
    """
    
    @property
    def name(self) -> str:
        return "Branch and Bound"
    
    @property
    def description(self) -> str:
        return "Branch and Bound with MST lower bound"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("bound_type", str, "mst", choices=["mst", "greedy", "simple"], description="Lower bound type"),
            ParameterSpec("search_order", str, "best_first", choices=["best_first", "depth_first"], description="Search order"),
        ]
    
    def _compute_mst_bound(self, graph, remaining: Set[NodeId], current: NodeId) -> float:
        """Compute MST lower bound for remaining nodes."""
        if len(remaining) <= 1:
            return 0.0
        
        # Simple greedy MST approximation
        nodes = list(remaining)
        in_mst = {nodes[0]}
        total = 0.0
        
        while len(in_mst) < len(nodes):
            min_edge = float('inf')
            best_node = None
            
            for node in in_mst:
                for neighbor in nodes:
                    if neighbor not in in_mst:
                        weight = graph.get_edge_weight(node, neighbor)
                        if weight > 0 and weight < min_edge:
                            min_edge = weight
                            best_node = neighbor
            
            if best_node is None:
                break
            
            in_mst.add(best_node)
            total += min_edge
        
        # Add minimum edge from current to remaining
        min_to_remaining = float('inf')
        for node in remaining:
            w = graph.get_edge_weight(current, node)
            if w > 0:
                min_to_remaining = min(min_to_remaining, w)
        
        if min_to_remaining < float('inf'):
            total += min_to_remaining
        
        return total
    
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
        
        bound_type = self._params["bound_type"]
        search_order = self._params["search_order"]
        
        best_solution: Optional[PathSolution] = None
        best_cost = float('inf')
        nodes_expanded = 0
        nodes_pruned = 0
        start_time = time.perf_counter()
        convergence = []
        
        # Determine start nodes
        if problem.start_end.fixed_start is not None:
            start_nodes = [problem.start_end.fixed_start]
        else:
            start_nodes = nodes
        
        # Initialize priority queue
        pq: List[BBNode] = []
        for start in start_nodes:
            remaining = set(nodes) - {start}
            lb = self._compute_mst_bound(graph, remaining, start) if bound_type == "mst" else 0.0
            heapq.heappush(pq, BBNode(lower_bound=lb, path=[start], visited={start}, cost=0.0))
        
        while pq:
            # Check budget
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, nodes=nodes_expanded):
                break
            
            node = heapq.heappop(pq)
            nodes_expanded += 1
            
            # Prune if lower bound exceeds best
            if node.lower_bound >= best_cost:
                nodes_pruned += 1
                self._emitter.emit(EventType.NODE_PRUNED, {"bound": node.lower_bound, "best": best_cost})
                continue
            
            self._emitter.emit(EventType.NODE_EXPANDED, {"depth": len(node.path), "bound": node.lower_bound})
            
            # Check if complete
            if len(node.path) == n:
                # Handle cycle requirement
                if problem.start_end.require_cycle:
                    if graph.has_edge(node.path[-1], node.path[0]):
                        final_cost = node.cost + graph.get_edge_weight(node.path[-1], node.path[0])
                        if final_cost < best_cost:
                            best_cost = final_cost
                            best_solution = PathSolution(
                                path=node.path + [node.path[0]],
                                cost=final_cost,
                                quality=SolutionQuality.OPTIMAL,
                            )
                            self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": final_cost})
                            convergence.append((elapsed, final_cost))
                else:
                    if problem.start_end.is_valid_end(node.path[-1], node.path[0]):
                        if node.cost < best_cost:
                            best_cost = node.cost
                            best_solution = PathSolution(
                                path=node.path.copy(),
                                cost=node.cost,
                                quality=SolutionQuality.OPTIMAL,
                            )
                            self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": node.cost})
                            convergence.append((elapsed, node.cost))
                continue
            
            # Branch: explore neighbors
            current = node.path[-1]
            for neighbor in graph.neighbors(current):
                if neighbor not in node.visited:
                    new_cost = node.cost + graph.get_edge_weight(current, neighbor)
                    
                    # Early pruning
                    if new_cost >= best_cost:
                        nodes_pruned += 1
                        continue
                    
                    new_visited = node.visited | {neighbor}
                    remaining = set(nodes) - new_visited
                    
                    # Compute bound
                    if bound_type == "mst":
                        lb = new_cost + self._compute_mst_bound(graph, remaining, neighbor)
                    else:
                        lb = new_cost
                    
                    if lb < best_cost:
                        new_node = BBNode(
                            lower_bound=lb,
                            path=node.path + [neighbor],
                            visited=new_visited,
                            cost=new_cost,
                        )
                        
                        if search_order == "depth_first":
                            # Use negative depth for DFS behavior
                            new_node.lower_bound = -len(new_node.path)
                        
                        heapq.heappush(pq, new_node)
                        self._emitter.emit(EventType.BRANCH, {"to": neighbor, "bound": lb})
        
        elapsed = time.perf_counter() - start_time
        status = SolverStatus.TIMEOUT if budget.is_exhausted(elapsed_seconds=elapsed) else SolverStatus.COMPLETED
        
        return SolverResult(
            solution=best_solution,
            status=status,
            runtime_seconds=elapsed,
            nodes_expanded=nodes_expanded,
            solutions_found=1 if best_solution else 0,
            convergence_history=convergence,
        )
