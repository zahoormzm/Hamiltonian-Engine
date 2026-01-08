"""
Tabu Search solver for path problems.

Memory-based local search that avoids revisiting recent moves.
"""

from __future__ import annotations
import time
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("tabu")
@register_solver("tabu_search")
class TabuSearchSolver(Solver):
    """
    Tabu Search for path optimization.
    
    Features:
    - Short-term memory (tabu list)
    - Aspiration criteria
    - Diversification strategies
    - Multiple neighborhood structures
    
    Suitable for n ≤ 5000
    """
    
    @property
    def name(self) -> str:
        return "Tabu Search"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("tabu_tenure", int, 20, min_value=1, max_value=1000),
            ParameterSpec("max_neighbors", int, 50, min_value=10),
            ParameterSpec("diversify_threshold", int, 100, min_value=10),
            ParameterSpec("intensify_threshold", int, 50, min_value=10),
            ParameterSpec("use_aspiration", bool, True),
        ]
    
    def _create_initial_solution(self, nodes, graph, problem) -> List[NodeId]:
        """Nearest neighbor heuristic."""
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
    
    def _generate_neighbors(self, path: List[NodeId], max_neighbors: int) -> List[Tuple[List[NodeId], Tuple]]:
        """Generate neighbor solutions with move descriptors."""
        neighbors = []
        n = len(path)
        
        if n < 2:
            return neighbors
        
        # 2-opt moves
        for _ in range(max_neighbors // 2):
            i, j = sorted(self._rng.sample(range(n), 2))
            if i + 1 < j:
                new_path = path[:i + 1] + list(reversed(path[i + 1:j + 1])) + path[j + 1:]
                move = ("2opt", i, j)
                neighbors.append((new_path, move))
        
        # Swap moves
        for _ in range(max_neighbors // 2):
            i, j = self._rng.sample(range(n), 2)
            new_path = path.copy()
            new_path[i], new_path[j] = new_path[j], new_path[i]
            move = ("swap", min(i, j), max(i, j))
            neighbors.append((new_path, move))
        
        return neighbors
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        n = len(nodes)
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.FEASIBLE),
                status=SolverStatus.COMPLETED, runtime_seconds=0,
            )
        
        tabu_tenure = self._params["tabu_tenure"]
        max_neighbors = self._params["max_neighbors"]
        diversify_threshold = self._params["diversify_threshold"]
        intensify_threshold = self._params["intensify_threshold"]
        use_aspiration = self._params["use_aspiration"]
        
        start_time = time.perf_counter()
        
        # Initialize
        current = self._create_initial_solution(nodes, graph, problem)
        current_cost = self._compute_cost(current, graph, problem)
        
        best = current.copy()
        best_cost = current_cost
        
        tabu_list: deque = deque(maxlen=tabu_tenure)
        iterations = 0
        stagnation = 0
        convergence = [(0.0, best_cost)]
        
        self._emitter.emit(EventType.SOLVER_START, {"initial_cost": current_cost})
        
        while True:
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, iterations=iterations):
                break
            
            iterations += 1
            self._emitter.set_iteration(iterations)
            
            # Generate and evaluate neighbors
            neighbors = self._generate_neighbors(current, max_neighbors)
            
            best_neighbor = None
            best_neighbor_cost = float('inf')
            best_move = None
            
            for neighbor, move in neighbors:
                cost = self._compute_cost(neighbor, graph, problem)
                
                # Check tabu status
                is_tabu = move in tabu_list
                
                # Aspiration: accept if better than best known
                if is_tabu and use_aspiration and cost < best_cost:
                    is_tabu = False
                
                if not is_tabu and cost < best_neighbor_cost:
                    best_neighbor = neighbor
                    best_neighbor_cost = cost
                    best_move = move
            
            # Move to best neighbor
            if best_neighbor is not None:
                current = best_neighbor
                current_cost = best_neighbor_cost
                tabu_list.append(best_move)
                
                if current_cost < best_cost:
                    best = current.copy()
                    best_cost = current_cost
                    stagnation = 0
                    convergence.append((elapsed, best_cost))
                    self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": best_cost})
                else:
                    stagnation += 1
            else:
                stagnation += 1
            
            # Diversification
            if stagnation > diversify_threshold:
                # Random restart
                current = self._create_initial_solution(nodes, graph, problem)
                current_cost = self._compute_cost(current, graph, problem)
                tabu_list.clear()
                stagnation = 0
                self._emitter.emit(EventType.RESTART, {"reason": "diversification"})
            
            # Intensification (return to best)
            elif stagnation == intensify_threshold:
                current = best.copy()
                current_cost = best_cost
                self._emitter.emit(EventType.RESTART, {"reason": "intensification"})
        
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
