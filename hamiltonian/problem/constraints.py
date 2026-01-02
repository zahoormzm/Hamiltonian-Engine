"""
Constraint definitions for path problems.

Provides flexible constraint specification for coverage, revisits, and start/end requirements.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set, Union

from hamilton.core.types import NodeId, PathSolution
from hamilton.graph.base import GraphBase


class Coverage(Enum):
    """Node coverage requirements."""
    ALL_NODES = auto()      # Must visit every node
    SUBSET = auto()         # Must visit specific subset
    WEIGHTED = auto()       # Visit nodes to maximize/minimize weighted sum
    MINIMUM_COUNT = auto()  # Visit at least N nodes


class RevisitPolicy(Enum):
    """Policy for revisiting nodes."""
    FORBIDDEN = auto()   # No node may be visited twice
    PENALIZED = auto()   # Revisits allowed but penalized
    ALLOWED = auto()     # Revisits freely allowed
    LIMITED = auto()     # Each node has a visit limit


@dataclass
class StartEndConstraint:
    """Constraints on path start and end nodes."""
    start_nodes: Optional[Set[NodeId]] = None   # Allowed start nodes (None = any)
    end_nodes: Optional[Set[NodeId]] = None     # Allowed end nodes (None = any)
    require_cycle: bool = False                  # Must return to start
    fixed_start: Optional[NodeId] = None        # Exact start node
    fixed_end: Optional[NodeId] = None          # Exact end node
    
    def is_valid_start(self, node: NodeId) -> bool:
        if self.fixed_start is not None:
            return node == self.fixed_start
        if self.start_nodes is not None:
            return node in self.start_nodes
        return True
    
    def is_valid_end(self, node: NodeId, start: NodeId) -> bool:
        if self.require_cycle:
            return node == start
        if self.fixed_end is not None:
            return node == self.fixed_end
        if self.end_nodes is not None:
            return node in self.end_nodes
        return True


class Constraint(ABC):
    """Abstract base for custom constraints."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable constraint name."""
        pass
    
    @abstractmethod
    def is_satisfied(self, solution: PathSolution, graph: GraphBase) -> bool:
        """Check if the solution satisfies this constraint."""
        pass
    
    @abstractmethod
    def violation_cost(self, solution: PathSolution, graph: GraphBase) -> float:
        """Return the cost of violating this constraint (0 if satisfied)."""
        pass
    
    def is_partial_valid(self, partial_path: List[NodeId], graph: GraphBase) -> bool:
        """Check if a partial path could potentially satisfy this constraint."""
        return True  # Default: optimistic


@dataclass
class CoverageConstraint(Constraint):
    """Constraint on which nodes must be visited."""
    coverage: Coverage = Coverage.ALL_NODES
    required_nodes: Optional[Set[NodeId]] = None
    min_count: int = 0
    node_weights: Optional[Dict[NodeId, float]] = None
    min_weighted_sum: float = 0.0
    
    @property
    def name(self) -> str:
        return f"Coverage({self.coverage.name})"
    
    def is_satisfied(self, solution: PathSolution, graph: GraphBase) -> bool:
        visited = solution.nodes_visited
        
        if self.coverage == Coverage.ALL_NODES:
            return visited == set(graph.nodes())
        elif self.coverage == Coverage.SUBSET:
            return self.required_nodes is not None and self.required_nodes.issubset(visited)
        elif self.coverage == Coverage.MINIMUM_COUNT:
            return len(visited) >= self.min_count
        elif self.coverage == Coverage.WEIGHTED:
            if self.node_weights is None:
                return True
            total = sum(self.node_weights.get(n, 0) for n in visited)
            return total >= self.min_weighted_sum
        return True
    
    def violation_cost(self, solution: PathSolution, graph: GraphBase) -> float:
        visited = solution.nodes_visited
        
        if self.coverage == Coverage.ALL_NODES:
            missing = len(set(graph.nodes()) - visited)
            return missing * 100.0
        elif self.coverage == Coverage.SUBSET and self.required_nodes:
            missing = len(self.required_nodes - visited)
            return missing * 100.0
        elif self.coverage == Coverage.MINIMUM_COUNT:
            shortfall = max(0, self.min_count - len(visited))
            return shortfall * 100.0
        return 0.0


@dataclass
class RevisitConstraint(Constraint):
    """Constraint on node revisits."""
    policy: RevisitPolicy = RevisitPolicy.FORBIDDEN
    revisit_penalty: float = 50.0
    max_visits_per_node: int = 1
    
    @property
    def name(self) -> str:
        return f"Revisit({self.policy.name})"
    
    def is_satisfied(self, solution: PathSolution, graph: GraphBase) -> bool:
        if self.policy == RevisitPolicy.ALLOWED:
            return True
        
        from collections import Counter
        visits = Counter(solution.path)
        
        if self.policy == RevisitPolicy.FORBIDDEN:
            return all(v == 1 for v in visits.values())
        elif self.policy == RevisitPolicy.LIMITED:
            return all(v <= self.max_visits_per_node for v in visits.values())
        return True
    
    def violation_cost(self, solution: PathSolution, graph: GraphBase) -> float:
        if self.policy in (RevisitPolicy.ALLOWED,):
            return 0.0
        
        from collections import Counter
        visits = Counter(solution.path)
        
        if self.policy == RevisitPolicy.FORBIDDEN:
            extra_visits = sum(v - 1 for v in visits.values() if v > 1)
            return extra_visits * self.revisit_penalty
        elif self.policy == RevisitPolicy.PENALIZED:
            extra_visits = sum(v - 1 for v in visits.values() if v > 1)
            return extra_visits * self.revisit_penalty
        elif self.policy == RevisitPolicy.LIMITED:
            extra_visits = sum(max(0, v - self.max_visits_per_node) for v in visits.values())
            return extra_visits * self.revisit_penalty
        return 0.0


@dataclass
class BudgetConstraint(Constraint):
    """Constraint on path cost/length budget."""
    max_cost: Optional[float] = None
    max_length: Optional[int] = None
    
    @property
    def name(self) -> str:
        return f"Budget(cost={self.max_cost}, len={self.max_length})"
    
    def is_satisfied(self, solution: PathSolution, graph: GraphBase) -> bool:
        if self.max_cost is not None and solution.cost > self.max_cost:
            return False
        if self.max_length is not None and len(solution) > self.max_length:
            return False
        return True
    
    def violation_cost(self, solution: PathSolution, graph: GraphBase) -> float:
        cost = 0.0
        if self.max_cost is not None:
            cost += max(0, solution.cost - self.max_cost)
        if self.max_length is not None:
            cost += max(0, len(solution) - self.max_length) * 10.0
        return cost


@dataclass
class EdgeConstraint(Constraint):
    """Constraint on required/forbidden edges."""
    required_edges: Set[tuple] = field(default_factory=set)
    forbidden_edges: Set[tuple] = field(default_factory=set)
    
    @property
    def name(self) -> str:
        return f"Edge(req={len(self.required_edges)}, forb={len(self.forbidden_edges)})"
    
    def is_satisfied(self, solution: PathSolution, graph: GraphBase) -> bool:
        edges = set(solution.edges)
        
        if not self.required_edges.issubset(edges):
            return False
        if edges & self.forbidden_edges:
            return False
        return True
    
    def violation_cost(self, solution: PathSolution, graph: GraphBase) -> float:
        edges = set(solution.edges)
        missing = len(self.required_edges - edges)
        forbidden_used = len(edges & self.forbidden_edges)
        return (missing + forbidden_used) * 100.0


@dataclass 
class CustomConstraint(Constraint):
    """User-defined constraint with custom validation function."""
    constraint_name: str
    check_fn: Callable[[PathSolution, GraphBase], bool]
    cost_fn: Optional[Callable[[PathSolution, GraphBase], float]] = None
    
    @property
    def name(self) -> str:
        return self.constraint_name
    
    def is_satisfied(self, solution: PathSolution, graph: GraphBase) -> bool:
        return self.check_fn(solution, graph)
    
    def violation_cost(self, solution: PathSolution, graph: GraphBase) -> float:
        if self.cost_fn:
            return self.cost_fn(solution, graph)
        return 0.0 if self.is_satisfied(solution, graph) else 1000.0
