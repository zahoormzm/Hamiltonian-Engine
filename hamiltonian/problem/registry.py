"""
Problem registry with pre-defined problem types.

Provides factory classes for common path problem variants.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Type

from hamilton.core.types import NodeId
from hamilton.graph.base import GraphBase
from hamilton.problem.base import PathProblem
from hamilton.problem.constraints import (
    BudgetConstraint,
    Constraint,
    Coverage,
    CoverageConstraint,
    RevisitConstraint,
    RevisitPolicy,
    StartEndConstraint,
)
from hamilton.problem.objectives import (
    NetProfit,
    ObjectiveFunction,
    TotalDistance,
    TotalProfit,
)


class HamiltonianPath(PathProblem):
    """
    Hamiltonian Path Problem.
    
    Find a path that visits every node exactly once.
    """
    
    def __init__(
        self,
        graph: GraphBase,
        start: Optional[NodeId] = None,
        end: Optional[NodeId] = None,
        **kwargs: Any,
    ):
        constraints = [
            CoverageConstraint(coverage=Coverage.ALL_NODES),
            RevisitConstraint(policy=RevisitPolicy.FORBIDDEN),
        ]
        
        start_end = StartEndConstraint(
            fixed_start=start,
            fixed_end=end,
            require_cycle=False,
        )
        
        super().__init__(
            graph=graph,
            objective=TotalDistance(),
            constraints=constraints,
            start_end=start_end,
            name="Hamiltonian Path",
            metadata={"start": start, "end": end, **kwargs},
        )


class HamiltonianCycle(PathProblem):
    """
    Hamiltonian Cycle Problem.
    
    Find a cycle that visits every node exactly once and returns to start.
    """
    
    def __init__(
        self,
        graph: GraphBase,
        start: Optional[NodeId] = None,
        **kwargs: Any,
    ):
        constraints = [
            CoverageConstraint(coverage=Coverage.ALL_NODES),
            RevisitConstraint(policy=RevisitPolicy.FORBIDDEN),
        ]
        
        start_end = StartEndConstraint(
            fixed_start=start,
            require_cycle=True,
        )
        
        super().__init__(
            graph=graph,
            objective=TotalDistance(),
            constraints=constraints,
            start_end=start_end,
            name="Hamiltonian Cycle",
            metadata={"start": start, **kwargs},
        )


class TSP(PathProblem):
    """
    Traveling Salesman Problem.
    
    Find the minimum-cost Hamiltonian cycle.
    """
    
    def __init__(
        self,
        graph: GraphBase,
        start: Optional[NodeId] = None,
        **kwargs: Any,
    ):
        constraints = [
            CoverageConstraint(coverage=Coverage.ALL_NODES),
            RevisitConstraint(policy=RevisitPolicy.FORBIDDEN),
        ]
        
        start_end = StartEndConstraint(
            fixed_start=start,
            require_cycle=True,
        )
        
        super().__init__(
            graph=graph,
            objective=TotalDistance(),
            constraints=constraints,
            start_end=start_end,
            name="Traveling Salesman Problem",
            metadata={"start": start, **kwargs},
        )


class Orienteering(PathProblem):
    """
    Orienteering Problem.
    
    Maximize profit collected from visited nodes within a budget constraint.
    """
    
    def __init__(
        self,
        graph: GraphBase,
        profits: Dict[NodeId, float],
        budget: float,
        start: Optional[NodeId] = None,
        end: Optional[NodeId] = None,
        **kwargs: Any,
    ):
        constraints = [
            RevisitConstraint(policy=RevisitPolicy.FORBIDDEN),
            BudgetConstraint(max_cost=budget),
        ]
        
        start_end = StartEndConstraint(
            fixed_start=start,
            fixed_end=end,
        )
        
        super().__init__(
            graph=graph,
            objective=TotalProfit(node_profits=profits),
            constraints=constraints,
            start_end=start_end,
            name="Orienteering Problem",
            metadata={"profits": profits, "budget": budget, **kwargs},
        )


class PrizeCollecting(PathProblem):
    """
    Prize-Collecting TSP.
    
    Maximize profit minus travel cost. Not required to visit all nodes.
    """
    
    def __init__(
        self,
        graph: GraphBase,
        profits: Dict[NodeId, float],
        cost_weight: float = 1.0,
        start: Optional[NodeId] = None,
        require_return: bool = False,
        **kwargs: Any,
    ):
        constraints = [
            RevisitConstraint(policy=RevisitPolicy.FORBIDDEN),
        ]
        
        start_end = StartEndConstraint(
            fixed_start=start,
            require_cycle=require_return,
        )
        
        super().__init__(
            graph=graph,
            objective=NetProfit(node_profits=profits, cost_weight=cost_weight),
            constraints=constraints,
            start_end=start_end,
            name="Prize-Collecting TSP",
            metadata={"profits": profits, "cost_weight": cost_weight, **kwargs},
        )


class LongestPath(PathProblem):
    """
    Longest Path Problem.
    
    Find the longest simple path in a graph.
    """
    
    def __init__(
        self,
        graph: GraphBase,
        start: Optional[NodeId] = None,
        end: Optional[NodeId] = None,
        **kwargs: Any,
    ):
        from hamilton.problem.objectives import PathLength
        
        constraints = [
            RevisitConstraint(policy=RevisitPolicy.FORBIDDEN),
        ]
        
        start_end = StartEndConstraint(
            fixed_start=start,
            fixed_end=end,
        )
        
        super().__init__(
            graph=graph,
            objective=PathLength(minimize=False),
            constraints=constraints,
            start_end=start_end,
            name="Longest Path",
            metadata={"start": start, "end": end, **kwargs},
        )


class ProblemRegistry:
    """Registry for problem types."""
    
    _problems: Dict[str, Type[PathProblem]] = {
        "hamiltonian_path": HamiltonianPath,
        "hamiltonian_cycle": HamiltonianCycle,
        "tsp": TSP,
        "orienteering": Orienteering,
        "prize_collecting": PrizeCollecting,
        "longest_path": LongestPath,
    }
    
    @classmethod
    def register(cls, name: str, problem_class: Type[PathProblem]) -> None:
        """Register a new problem type."""
        cls._problems[name.lower()] = problem_class
    
    @classmethod
    def get(cls, name: str) -> Type[PathProblem]:
        """Get a problem class by name."""
        name = name.lower()
        if name not in cls._problems:
            raise ValueError(f"Unknown problem: {name}. Available: {list(cls._problems.keys())}")
        return cls._problems[name]
    
    @classmethod
    def create(cls, name: str, graph: GraphBase, **kwargs: Any) -> PathProblem:
        """Create a problem instance."""
        problem_class = cls.get(name)
        return problem_class(graph=graph, **kwargs)
    
    @classmethod
    def list_problems(cls) -> List[str]:
        """List all registered problem types."""
        return list(cls._problems.keys())
