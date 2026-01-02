"""
Objective functions for path problems.

Defines how solution quality is measured and optimized.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Dict, List, Optional

from hamilton.core.types import NodeId, PathSolution
from hamilton.graph.base import GraphBase


class ObjectiveType(Enum):
    """Type of optimization objective."""
    MINIMIZE = auto()
    MAXIMIZE = auto()


class ObjectiveFunction(ABC):
    """Abstract base for objective functions."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable objective name."""
        pass
    
    @property
    @abstractmethod
    def objective_type(self) -> ObjectiveType:
        """Whether to minimize or maximize."""
        pass
    
    @abstractmethod
    def evaluate(self, solution: PathSolution, graph: GraphBase) -> float:
        """Compute the objective value for a solution."""
        pass
    
    def is_better(self, value1: float, value2: float) -> bool:
        """Check if value1 is better than value2."""
        if self.objective_type == ObjectiveType.MINIMIZE:
            return value1 < value2
        return value1 > value2
    
    def best_value(self, values: List[float]) -> float:
        """Return the best value from a list."""
        if self.objective_type == ObjectiveType.MINIMIZE:
            return min(values)
        return max(values)


@dataclass
class TotalDistance(ObjectiveFunction):
    """Minimize total path distance/cost."""
    
    @property
    def name(self) -> str:
        return "TotalDistance"
    
    @property
    def objective_type(self) -> ObjectiveType:
        return ObjectiveType.MINIMIZE
    
    def evaluate(self, solution: PathSolution, graph: GraphBase) -> float:
        total = 0.0
        for i in range(len(solution.path) - 1):
            total += graph.get_edge_weight(solution.path[i], solution.path[i + 1])
        return total


@dataclass
class TotalProfit(ObjectiveFunction):
    """Maximize total profit from visited nodes."""
    node_profits: Dict[NodeId, float]
    
    @property
    def name(self) -> str:
        return "TotalProfit"
    
    @property
    def objective_type(self) -> ObjectiveType:
        return ObjectiveType.MAXIMIZE
    
    def evaluate(self, solution: PathSolution, graph: GraphBase) -> float:
        return sum(self.node_profits.get(node, 0) for node in solution.nodes_visited)


@dataclass
class PathLength(ObjectiveFunction):
    """Minimize or maximize path length (number of nodes)."""
    minimize: bool = True
    
    @property
    def name(self) -> str:
        return "PathLength"
    
    @property
    def objective_type(self) -> ObjectiveType:
        return ObjectiveType.MINIMIZE if self.minimize else ObjectiveType.MAXIMIZE
    
    def evaluate(self, solution: PathSolution, graph: GraphBase) -> float:
        return float(len(solution.path))


@dataclass
class NetProfit(ObjectiveFunction):
    """Maximize profit minus travel cost (for orienteering)."""
    node_profits: Dict[NodeId, float]
    cost_weight: float = 1.0
    
    @property
    def name(self) -> str:
        return "NetProfit"
    
    @property
    def objective_type(self) -> ObjectiveType:
        return ObjectiveType.MAXIMIZE
    
    def evaluate(self, solution: PathSolution, graph: GraphBase) -> float:
        profit = sum(self.node_profits.get(node, 0) for node in solution.nodes_visited)
        cost = sum(graph.get_edge_weight(solution.path[i], solution.path[i + 1])
                  for i in range(len(solution.path) - 1))
        return profit - self.cost_weight * cost


@dataclass
class WeightedSum(ObjectiveFunction):
    """Weighted combination of multiple objectives."""
    objectives: List[ObjectiveFunction]
    weights: List[float]
    minimize: bool = True
    
    @property
    def name(self) -> str:
        names = "+".join(f"{w}*{o.name}" for o, w in zip(self.objectives, self.weights))
        return f"WeightedSum({names})"
    
    @property
    def objective_type(self) -> ObjectiveType:
        return ObjectiveType.MINIMIZE if self.minimize else ObjectiveType.MAXIMIZE
    
    def evaluate(self, solution: PathSolution, graph: GraphBase) -> float:
        total = 0.0
        for obj, weight in zip(self.objectives, self.weights):
            value = obj.evaluate(solution, graph)
            # Negate if objective types don't match
            if obj.objective_type != self.objective_type:
                value = -value
            total += weight * value
        return total


@dataclass
class Makespan(ObjectiveFunction):
    """Minimize maximum edge weight in path (bottleneck objective)."""
    
    @property
    def name(self) -> str:
        return "Makespan"
    
    @property
    def objective_type(self) -> ObjectiveType:
        return ObjectiveType.MINIMIZE
    
    def evaluate(self, solution: PathSolution, graph: GraphBase) -> float:
        if len(solution.path) < 2:
            return 0.0
        return max(
            graph.get_edge_weight(solution.path[i], solution.path[i + 1])
            for i in range(len(solution.path) - 1)
        )


@dataclass
class CustomObjective(ObjectiveFunction):
    """User-defined objective function."""
    objective_name: str
    eval_fn: Callable[[PathSolution, GraphBase], float]
    obj_type: ObjectiveType = ObjectiveType.MINIMIZE
    
    @property
    def name(self) -> str:
        return self.objective_name
    
    @property
    def objective_type(self) -> ObjectiveType:
        return self.obj_type
    
    def evaluate(self, solution: PathSolution, graph: GraphBase) -> float:
        return self.eval_fn(solution, graph)


# Common objective instances
MINIMIZE_DISTANCE = TotalDistance()
MINIMIZE_LENGTH = PathLength(minimize=True)
MAXIMIZE_LENGTH = PathLength(minimize=False)
MINIMIZE_MAKESPAN = Makespan()
