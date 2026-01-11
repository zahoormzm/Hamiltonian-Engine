"""
Adaptive hybrid solver that switches strategies based on problem size and stagnation.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, SolverRegistry, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("adaptive")
@register_solver("hybrid")
class AdaptiveSolver(Solver):
    """
    Adaptive solver that selects strategy based on graph characteristics.
    
    Features:
    - Automatic solver selection based on graph size
    - Strategy switching on stagnation
    - Combines strengths of multiple approaches
    """
    
    @property
    def name(self) -> str:
        return "Adaptive Hybrid"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("exact_threshold", int, 15, min_value=5, max_value=25,
                         description="Use exact solver below this size"),
            ParameterSpec("small_threshold", int, 100, min_value=20,
                         description="Use advanced heuristics below this size"),
            ParameterSpec("switch_on_stagnation", bool, True),
            ParameterSpec("stagnation_threshold", int, 20, min_value=5),
        ]
    
    def _select_solver(self, n: int) -> str:
        """Select appropriate solver based on graph size."""
        exact_threshold = self._params["exact_threshold"]
        small_threshold = self._params["small_threshold"]
        
        if n <= exact_threshold:
            return "branch_bound"
        elif n <= small_threshold:
            return "genetic"
        elif n <= 500:
            return "ils"
        else:
            return "greedy"
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        n = problem.graph.num_nodes
        start_time = time.perf_counter()
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.FEASIBLE),
                status=SolverStatus.COMPLETED, runtime_seconds=0,
            )
        
        solver_name = self._select_solver(n)
        self._emitter.emit(EventType.SOLVER_START, {"selected_solver": solver_name, "n": n})
        
        switch_on_stagnation = self._params["switch_on_stagnation"]
        stagnation_threshold = self._params["stagnation_threshold"]
        
        # Initial solver run
        try:
            solver = SolverRegistry.get(solver_name, seed=self._seed)
        except ValueError:
            # Fallback to greedy
            solver = SolverRegistry.get("greedy", seed=self._seed)
        
        # Allocate time budget
        time_limit = budget.time_seconds or 60.0
        first_phase_time = time_limit * 0.6 if switch_on_stagnation else time_limit
        
        first_budget = Budget(time_seconds=first_phase_time)
        result = solver.solve(problem, first_budget)
        
        best_solution = result.solution
        best_cost = result.solution.cost if result.solution else float('inf')
        convergence = result.convergence_history.copy()
        total_iterations = result.iterations
        
        # Check for stagnation and switch strategy
        if switch_on_stagnation:
            remaining_time = time_limit - (time.perf_counter() - start_time)
            
            if remaining_time > 5 and result.solution:
                # Detect stagnation
                if len(convergence) < 2 or (convergence[-1][1] == convergence[0][1] if len(convergence) > 1 else True):
                    # Try different solver
                    alt_solvers = ["sa", "aco", "tabu"] if n <= 500 else ["ils", "greedy"]
                    alt_solver_name = self._rng.choice([s for s in alt_solvers if s != solver_name])
                    
                    self._emitter.emit(EventType.RESTART, {"reason": "strategy_switch", "new_solver": alt_solver_name})
                    
                    try:
                        alt_solver = SolverRegistry.get(alt_solver_name, seed=self._seed)
                        alt_budget = Budget(time_seconds=remaining_time * 0.8)
                        alt_result = alt_solver.solve(problem, alt_budget)
                        
                        if alt_result.solution and alt_result.solution.cost < best_cost:
                            best_solution = alt_result.solution
                            best_cost = alt_result.solution.cost
                            convergence.extend(alt_result.convergence_history)
                            self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": best_cost, "solver": alt_solver_name})
                        
                        total_iterations += alt_result.iterations
                    except:
                        pass
        
        return SolverResult(
            solution=best_solution,
            status=SolverStatus.COMPLETED,
            runtime_seconds=time.perf_counter() - start_time,
            iterations=total_iterations,
            solutions_found=1 if best_solution else 0,
            convergence_history=convergence,
        )
