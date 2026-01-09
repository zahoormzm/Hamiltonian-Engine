"""
Beam Search solver for path problems.

Breadth-limited tree search balancing exploration and memory.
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
class BeamNode:
    """Node in beam search."""
    priority: float  # Lower is better
    path: List[NodeId] = field(compare=False)
    visited: Set[NodeId] = field(compare=False)
    cost: float = field(compare=False)


@register_solver("beam_search")
class BeamSearchSolver(Solver):
    """
    Beam Search for large graphs.
    
    Features:
    - Configurable beam width
    - Greedy heuristic for prioritization
    - Memory-efficient for large graphs
    
    Suitable for n ≤ 50000
    """
    
    @property
    def name(self) -> str:
        return "Beam Search"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("beam_width", int, 100, min_value=1, max_value=10000),
            ParameterSpec("use_heuristic", bool, True),
            ParameterSpec("heuristic_weight", float, 1.0, min_value=0.0),
        ]
    
    def _estimate_remaining(self, current: NodeId, visited: Set[NodeId], all_nodes: Set[NodeId], graph) -> float:
        """Estimate cost to complete path (heuristic)."""
        remaining = all_nodes - visited
        if not remaining:
            return 0.0
        
        # Minimum edge from current to any unvisited
        min_out = float('inf')
        for node in graph.neighbors(current):
            if node in remaining:
                min_out = min(min_out, graph.get_edge_weight(current, node))
        
        if min_out == float('inf'):
            min_out = 0
        
        return min_out * len(remaining) * 0.5  # Optimistic estimate
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        n = len(nodes)
        all_nodes = set(nodes)
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.FEASIBLE),
                status=SolverStatus.COMPLETED, runtime_seconds=0,
            )
        
        beam_width = self._params["beam_width"]
        use_heuristic = self._params["use_heuristic"]
        h_weight = self._params["heuristic_weight"]
        
        start_time = time.perf_counter()
        best_solution: Optional[PathSolution] = None
        best_cost = float('inf')
        convergence = []
        
        # Initialize beam with start nodes
        if problem.start_end.fixed_start:
            starts = [problem.start_end.fixed_start]
        else:
            starts = nodes[:min(beam_width, n)]
        
        beam: List[BeamNode] = []
        for start in starts:
            h = self._estimate_remaining(start, {start}, all_nodes, graph) if use_heuristic else 0
            heapq.heappush(beam, BeamNode(priority=h, path=[start], visited={start}, cost=0.0))
        
        iterations = 0
        
        while beam:
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, iterations=iterations):
                break
            
            iterations += 1
            self._emitter.set_iteration(iterations)
            
            # Expand current beam
            next_beam: List[BeamNode] = []
            
            for node in beam:
                if len(node.path) == n:
                    # Complete path found
                    path = node.path
                    if problem.start_end.require_cycle:
                        if graph.has_edge(path[-1], path[0]):
                            final_cost = node.cost + graph.get_edge_weight(path[-1], path[0])
                            path = path + [path[0]]
                        else:
                            continue
                    else:
                        final_cost = node.cost
                    
                    if final_cost < best_cost:
                        best_cost = final_cost
                        best_solution = PathSolution(path=path, cost=final_cost, quality=SolutionQuality.FEASIBLE)
                        convergence.append((elapsed, best_cost))
                        self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": best_cost})
                    continue
                
                # Expand to neighbors
                current = node.path[-1]
                for neighbor in graph.neighbors(current):
                    if neighbor not in node.visited:
                        new_cost = node.cost + graph.get_edge_weight(current, neighbor)
                        new_visited = node.visited | {neighbor}
                        
                        if use_heuristic:
                            h = self._estimate_remaining(neighbor, new_visited, all_nodes, graph)
                            priority = new_cost + h_weight * h
                        else:
                            priority = new_cost
                        
                        new_node = BeamNode(
                            priority=priority,
                            path=node.path + [neighbor],
                            visited=new_visited,
                            cost=new_cost,
                        )
                        heapq.heappush(next_beam, new_node)
            
            # Prune to beam width
            beam = heapq.nsmallest(beam_width, next_beam)
            self._emitter.emit(EventType.BEAM_PRUNE, {"kept": len(beam), "total": len(next_beam)})
        
        return SolverResult(
            solution=best_solution,
            status=SolverStatus.COMPLETED,
            runtime_seconds=time.perf_counter() - start_time,
            iterations=iterations,
            solutions_found=1 if best_solution else 0,
            convergence_history=convergence,
        )
