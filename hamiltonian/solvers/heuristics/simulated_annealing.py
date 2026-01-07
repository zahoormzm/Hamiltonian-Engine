"""
Simulated Annealing solver for path problems.

Temperature-based probabilistic local search.
"""

from __future__ import annotations
import math
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("simulated_annealing")
@register_solver("sa")
class SimulatedAnnealingSolver(Solver):
    """
    Simulated Annealing for path optimization.
    
    Features:
    - Configurable cooling schedules (geometric, linear, adaptive)
    - Multiple neighborhood operators
    - Reheating on stagnation
    
    Suitable for n ≤ 5000
    """
    
    @property
    def name(self) -> str:
        return "Simulated Annealing"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("initial_temp", float, 1000.0, min_value=1.0),
            ParameterSpec("final_temp", float, 0.01, min_value=0.0001),
            ParameterSpec("cooling_rate", float, 0.995, min_value=0.8, max_value=0.9999),
            ParameterSpec("iterations_per_temp", int, 100, min_value=1),
            ParameterSpec("cooling_schedule", str, "geometric", choices=["geometric", "linear", "adaptive"]),
            ParameterSpec("reheat_threshold", int, 500, min_value=100),
        ]
    
    def _create_initial_solution(self, nodes: List[NodeId], graph, problem) -> List[NodeId]:
        """Create greedy initial solution."""
        available = set(nodes)
        path = []
        
        # Start node
        if problem.start_end.fixed_start:
            current = problem.start_end.fixed_start
        else:
            current = self._rng.choice(list(available))
        
        path.append(current)
        available.remove(current)
        
        # Nearest neighbor construction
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
        """Compute path cost with penalties."""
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
    
    def _neighbor_swap(self, path: List[NodeId]) -> List[NodeId]:
        """Generate neighbor by swapping two random positions."""
        new_path = path.copy()
        i, j = self._rng.sample(range(len(path)), 2)
        new_path[i], new_path[j] = new_path[j], new_path[i]
        return new_path
    
    def _neighbor_2opt(self, path: List[NodeId]) -> List[NodeId]:
        """Generate neighbor using 2-opt move."""
        if len(path) < 4:
            return self._neighbor_swap(path)
        
        new_path = path.copy()
        i, j = sorted(self._rng.sample(range(len(path)), 2))
        new_path[i:j + 1] = reversed(new_path[i:j + 1])
        return new_path
    
    def _neighbor_insert(self, path: List[NodeId]) -> List[NodeId]:
        """Generate neighbor by removing and reinserting a node."""
        if len(path) < 3:
            return self._neighbor_swap(path)
        
        new_path = path.copy()
        i = self._rng.randrange(len(path))
        node = new_path.pop(i)
        j = self._rng.randrange(len(new_path) + 1)
        new_path.insert(j, node)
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
        
        initial_temp = self._params["initial_temp"]
        final_temp = self._params["final_temp"]
        cooling_rate = self._params["cooling_rate"]
        iters_per_temp = self._params["iterations_per_temp"]
        schedule = self._params["cooling_schedule"]
        reheat_threshold = self._params["reheat_threshold"]
        
        start_time = time.perf_counter()
        
        # Initialize
        current = self._create_initial_solution(nodes, graph, problem)
        current_cost = self._compute_cost(current, graph, problem)
        
        best = current.copy()
        best_cost = current_cost
        
        temp = initial_temp
        iterations = 0
        stagnation = 0
        convergence = [(0.0, best_cost)]
        
        self._emitter.emit(EventType.SOLVER_START, {"initial_cost": current_cost})
        
        while temp > final_temp:
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, iterations=iterations):
                break
            
            for _ in range(iters_per_temp):
                iterations += 1
                
                # Generate neighbor
                move_type = self._rng.choice(["swap", "2opt", "insert"])
                if move_type == "swap":
                    neighbor = self._neighbor_swap(current)
                elif move_type == "2opt":
                    neighbor = self._neighbor_2opt(current)
                else:
                    neighbor = self._neighbor_insert(current)
                
                neighbor_cost = self._compute_cost(neighbor, graph, problem)
                delta = neighbor_cost - current_cost
                
                # Accept or reject
                if delta < 0:
                    current = neighbor
                    current_cost = neighbor_cost
                    self._emitter.emit(EventType.ACCEPTANCE, {"delta": delta, "temp": temp})
                    
                    if current_cost < best_cost:
                        best = current.copy()
                        best_cost = current_cost
                        stagnation = 0
                        convergence.append((elapsed, best_cost))
                        self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": best_cost})
                elif self._rng.random() < math.exp(-delta / temp):
                    current = neighbor
                    current_cost = neighbor_cost
                    self._emitter.emit(EventType.ACCEPTANCE, {"delta": delta, "temp": temp, "prob": True})
                else:
                    self._emitter.emit(EventType.REJECTION, {"delta": delta, "temp": temp})
                    stagnation += 1
            
            # Cooling
            if schedule == "geometric":
                temp *= cooling_rate
            elif schedule == "linear":
                temp -= (initial_temp - final_temp) / (budget.time_seconds or 60) * iters_per_temp * 0.01
                temp = max(temp, final_temp)
            else:  # adaptive
                if stagnation > reheat_threshold // 4:
                    temp *= 0.99
                else:
                    temp *= cooling_rate
            
            self._emitter.emit(EventType.TEMPERATURE_UPDATE, {"temp": temp})
            
            # Reheat on stagnation
            if stagnation > reheat_threshold:
                temp = initial_temp * 0.5
                stagnation = 0
                self._emitter.emit(EventType.RESTART, {"reason": "reheat"})
        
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
