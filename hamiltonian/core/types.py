"""
Type definitions for the Hamilton engine.

This module defines the fundamental types used throughout the framework,
ensuring type safety and consistency across all components.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Generic,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    Union,
)
import hashlib
import json
from datetime import datetime


# =============================================================================
# Primitive Types
# =============================================================================

NodeId = Union[int, str]
"""Unique identifier for a node in a graph."""

EdgeId = Tuple[NodeId, NodeId]
"""Edge represented as (source, target) tuple."""

Weight = float
"""Edge or node weight."""

Position = Tuple[float, ...]
"""Position in n-dimensional space (typically 2D or 3D)."""


# =============================================================================
# Enums
# =============================================================================

class GraphType(Enum):
    """Type of graph representation."""
    ADJACENCY_LIST = auto()
    ADJACENCY_MATRIX = auto()
    GEOMETRIC = auto()
    IMPLICIT = auto()


class SolverStatus(Enum):
    """Status of a solver execution."""
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    TIMEOUT = auto()
    FAILED = auto()
    CANCELLED = auto()


class SolutionQuality(Enum):
    """Quality classification of a solution."""
    OPTIMAL = auto()      # Proven optimal
    FEASIBLE = auto()     # Valid but not proven optimal
    PARTIAL = auto()      # Incomplete solution
    INFEASIBLE = auto()   # Violates constraints
    UNKNOWN = auto()      # Quality not determined


# =============================================================================
# Data Classes
# =============================================================================

@dataclass(frozen=True)
class NodeData:
    """Data associated with a node."""
    id: NodeId
    weight: Weight = 1.0
    position: Optional[Position] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    def __hash__(self) -> int:
        return hash(self.id)


@dataclass(frozen=True)
class EdgeData:
    """Data associated with an edge."""
    source: NodeId
    target: NodeId
    weight: Weight = 1.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def id(self) -> EdgeId:
        return (self.source, self.target)
    
    def __hash__(self) -> int:
        return hash(self.id)


@dataclass
class PathSolution:
    """
    A solution to a path problem.
    
    Attributes:
        path: Ordered sequence of node IDs representing the path
        cost: Total cost/objective value of the solution
        quality: Quality classification
        is_valid: Whether the path satisfies all constraints
        metadata: Additional solver-specific information
    """
    path: List[NodeId]
    cost: float
    quality: SolutionQuality = SolutionQuality.UNKNOWN
    is_valid: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __len__(self) -> int:
        return len(self.path)
    
    def __iter__(self):
        return iter(self.path)
    
    def __getitem__(self, idx: int) -> NodeId:
        return self.path[idx]
    
    @property
    def edges(self) -> List[EdgeId]:
        """Return the edges traversed by this path."""
        return [(self.path[i], self.path[i + 1]) for i in range(len(self.path) - 1)]
    
    @property
    def nodes_visited(self) -> Set[NodeId]:
        """Return the set of unique nodes visited."""
        return set(self.path)
    
    @property
    def is_cycle(self) -> bool:
        """Check if the path forms a cycle."""
        return len(self.path) > 1 and self.path[0] == self.path[-1]
    
    def hash(self) -> str:
        """Compute a deterministic hash of the solution."""
        data = json.dumps({"path": self.path, "cost": self.cost}, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()[:16]


@dataclass
class SolverResult:
    """
    Complete result of a solver execution.
    
    Attributes:
        solution: Best solution found (may be None if failed)
        status: Final status of the solver
        runtime_seconds: Wall-clock time taken
        iterations: Number of iterations/generations
        nodes_expanded: Number of nodes explored (for tree searches)
        solutions_found: Total number of valid solutions found
        convergence_history: Cost over time for analysis
        events: Recorded solver events
        parameters: Solver parameters used
        seed: Random seed for reproducibility
        timestamp: When the solve was completed
    """
    solution: Optional[PathSolution]
    status: SolverStatus
    runtime_seconds: float
    iterations: int = 0
    nodes_expanded: int = 0
    solutions_found: int = 0
    convergence_history: List[Tuple[float, float]] = field(default_factory=list)
    events: List[Any] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    timestamp: datetime = field(default_factory=datetime.now)
    
    @property
    def success(self) -> bool:
        """Check if solver found a valid solution."""
        return (
            self.status == SolverStatus.COMPLETED
            and self.solution is not None
            and self.solution.is_valid
        )
    
    @property
    def best_cost(self) -> Optional[float]:
        """Return the best cost found, or None."""
        return self.solution.cost if self.solution else None
    
    def summary(self) -> Dict[str, Any]:
        """Return a summary dict for logging/comparison."""
        return {
            "status": self.status.name,
            "success": self.success,
            "best_cost": self.best_cost,
            "runtime_seconds": self.runtime_seconds,
            "iterations": self.iterations,
            "nodes_expanded": self.nodes_expanded,
            "solutions_found": self.solutions_found,
        }


@dataclass
class Budget:
    """
    Resource budget for solver execution.
    
    Supports multiple budget types that can be combined.
    """
    time_seconds: Optional[float] = None
    iterations: Optional[int] = None
    nodes: Optional[int] = None
    solutions: Optional[int] = None
    
    def is_exhausted(
        self,
        elapsed_seconds: float = 0,
        iterations: int = 0,
        nodes: int = 0,
        solutions: int = 0,
    ) -> bool:
        """Check if any budget limit has been reached."""
        if self.time_seconds is not None and elapsed_seconds >= self.time_seconds:
            return True
        if self.iterations is not None and iterations >= self.iterations:
            return True
        if self.nodes is not None and nodes >= self.nodes:
            return True
        if self.solutions is not None and solutions >= self.solutions:
            return True
        return False


@dataclass
class ParameterSpec:
    """Specification for a solver parameter."""
    name: str
    type: type
    default: Any
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    choices: Optional[List[Any]] = None
    description: str = ""
    
    def validate(self, value: Any) -> bool:
        """Validate a parameter value."""
        if not isinstance(value, self.type):
            return False
        if self.min_value is not None and value < self.min_value:
            return False
        if self.max_value is not None and value > self.max_value:
            return False
        if self.choices is not None and value not in self.choices:
            return False
        return True


# =============================================================================
# Type Variables
# =============================================================================

T = TypeVar("T")
GraphT = TypeVar("GraphT", bound="Graph")
SolverT = TypeVar("SolverT", bound="Solver")


# =============================================================================
# Callback Types
# =============================================================================

ProgressCallback = Callable[[float, Optional[PathSolution]], None]
"""Callback for progress updates: (progress_fraction, current_best_solution)"""

EventCallback = Callable[["Event"], None]
"""Callback for solver events."""

StopCondition = Callable[[SolverResult], bool]
"""Custom stop condition: returns True to stop solver."""
