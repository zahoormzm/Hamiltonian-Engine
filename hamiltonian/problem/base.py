"""
Path problem base class and problem API.

Defines the unified interface for all path-type problems.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Type, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, PathSolution, SolverResult, SolutionQuality
from hamilton.graph.base import GraphBase
from hamilton.problem.constraints import (
    Constraint,
    Coverage,
    CoverageConstraint,
    RevisitConstraint,
    RevisitPolicy,
    StartEndConstraint,
)
from hamilton.problem.objectives import ObjectiveFunction, TotalDistance

if TYPE_CHECKING:
    from hamilton.solvers.base import Solver


@dataclass
class PathProblem:
    """
    Unified path problem specification.
    
    This class defines a general path problem that can represent:
    - Hamiltonian Path/Cycle
    - Traveling Salesman Problem (TSP)
    - Orienteering Problem
    - Prize-Collecting TSP
    - And many more variants
    
    Attributes:
        graph: The underlying graph
        objective: How to measure solution quality
        constraints: List of constraints to satisfy
        start_end: Start/end node requirements
        name: Human-readable problem name
        metadata: Additional problem-specific data
    """
    graph: GraphBase
    objective: ObjectiveFunction = field(default_factory=TotalDistance)
    constraints: List[Constraint] = field(default_factory=list)
    start_end: StartEndConstraint = field(default_factory=StartEndConstraint)
    name: str = "PathProblem"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def num_nodes(self) -> int:
        return self.graph.num_nodes
    
    @property
    def num_edges(self) -> int:
        return self.graph.num_edges
    
    def validate_solution(self, solution: PathSolution) -> tuple[bool, List[str]]:
        """
        Validate a solution against all constraints.
        
        Returns:
            Tuple of (is_valid, list_of_violation_messages)
        """
        violations = []
        
        # Check path connectivity
        for i in range(len(solution.path) - 1):
            if not self.graph.has_edge(solution.path[i], solution.path[i + 1]):
                violations.append(f"Missing edge: {solution.path[i]} -> {solution.path[i + 1]}")
        
        # Check start/end constraints
        if solution.path:
            if not self.start_end.is_valid_start(solution.path[0]):
                violations.append(f"Invalid start node: {solution.path[0]}")
            if not self.start_end.is_valid_end(solution.path[-1], solution.path[0]):
                violations.append(f"Invalid end node: {solution.path[-1]}")
        
        # Check all constraints
        for constraint in self.constraints:
            if not constraint.is_satisfied(solution, self.graph):
                violations.append(f"Constraint violated: {constraint.name}")
        
        return (len(violations) == 0, violations)
    
    def evaluate(self, solution: PathSolution) -> float:
        """Evaluate the objective value + constraint penalties."""
        base_cost = self.objective.evaluate(solution, self.graph)
        penalty = sum(c.violation_cost(solution, self.graph) for c in self.constraints)
        return base_cost + penalty
    
    def is_feasible(self, solution: PathSolution) -> bool:
        """Check if solution satisfies all constraints."""
        is_valid, _ = self.validate_solution(solution)
        return is_valid
    
    def create_solution(self, path: List[NodeId]) -> PathSolution:
        """Create a PathSolution from a path, computing cost and validity."""
        cost = 0.0
        for i in range(len(path) - 1):
            cost += self.graph.get_edge_weight(path[i], path[i + 1])
        
        solution = PathSolution(path=path, cost=cost)
        is_valid, _ = self.validate_solution(solution)
        solution.is_valid = is_valid
        
        # Set quality based on validation
        if is_valid:
            solution.quality = SolutionQuality.FEASIBLE
        else:
            solution.quality = SolutionQuality.INFEASIBLE
        
        return solution
    
    def solve(
        self,
        solver: str = "genetic",
        time_limit: Optional[float] = None,
        **solver_params: Any,
    ) -> SolverResult:
        """
        Solve the problem using the specified solver.
        
        Args:
            solver: Solver name or instance
            time_limit: Maximum time in seconds
            **solver_params: Additional solver parameters
            
        Returns:
            SolverResult with solution and statistics
        """
        from hamilton.solvers.base import SolverRegistry
        
        budget = Budget(time_seconds=time_limit) if time_limit else Budget(time_seconds=60.0)
        solver_instance = SolverRegistry.get(solver)
        solver_instance.set_parameters(**solver_params)
        
        return solver_instance.solve(self, budget)
    
    def summary(self) -> str:
        """Return a summary of the problem."""
        lines = [
            f"Problem: {self.name}",
            f"  Graph: {self.graph.num_nodes} nodes, {self.graph.num_edges} edges",
            f"  Objective: {self.objective.name} ({self.objective.objective_type.name})",
            f"  Constraints: {len(self.constraints)}",
        ]
        for c in self.constraints:
            lines.append(f"    - {c.name}")
        if self.start_end.fixed_start:
            lines.append(f"  Fixed start: {self.start_end.fixed_start}")
        if self.start_end.fixed_end:
            lines.append(f"  Fixed end: {self.start_end.fixed_end}")
        if self.start_end.require_cycle:
            lines.append("  Requires cycle: Yes")
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize problem specification."""
        return {
            "name": self.name,
            "graph_hash": self.graph.content_hash(),
            "objective": self.objective.name,
            "num_constraints": len(self.constraints),
            "require_cycle": self.start_end.require_cycle,
            "metadata": self.metadata,
        }


def create_problem(
    graph: GraphBase,
    problem_type: str = "hamiltonian_path",
    **kwargs: Any,
) -> PathProblem:
    """
    Factory function to create common problem types.
    
    Args:
        graph: The underlying graph
        problem_type: One of 'hamiltonian_path', 'hamiltonian_cycle', 'tsp', etc.
        **kwargs: Problem-specific parameters
    """
    from hamilton.problem.registry import ProblemRegistry
    return ProblemRegistry.create(problem_type, graph, **kwargs)
