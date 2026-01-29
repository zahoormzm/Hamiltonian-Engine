"""
Type definitions for the whole framework.

Keeping all the types in one place so they're consistent everywhere.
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
# Basic Types
# =============================================================================

NodeId = Union[int, str]
"""Node identifier - can be int or string"""

EdgeId = Tuple[NodeId, NodeId]
"""Edge as (source, target) tuple"""

Weight = float
"""Edge or node weight"""

Position = Tuple[float, ...]
"""Position in n-dimensional space (usually 2D)"""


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
    """What state the solver is in."""
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    TIMEOUT = auto()
    FAILED = auto()
    CANCELLED = auto()


class SolutionQuality(Enum):
    """How good is the solution we found?"""
    OPTIMAL = auto()      # proven optimal
    FEASIBLE = auto()     # valid but might not be optimal
    PARTIAL = auto()      # incomplete
    INFEASIBLE = auto()   # violates constraints
    UNKNOWN = auto()      # dunno


# =============================================================================
# Data Classes
# =============================================================================

@dataclass(frozen=True)
class NodeData:
    """Data for a node."""
    id: NodeId
    weight: Weight = 1.0
    position: Optional[Position] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    def __hash__(self) -> int:
        return hash(self.id)


@dataclass(frozen=True)
class EdgeData:
    """Data for an edge."""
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
    
    path: the nodes in order
    cost: total cost/objective value
    quality: how good is it
    is_valid: does it satisfy constraints
    metadata: extra stuff from the solver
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
        """Get edges in the path."""
        return [(self.path[i], self.path[i + 1]) for i in range(len(self.path) - 1)]
    
    @property
    def nodes_visited(self) -> Set[NodeId]:
        """Unique nodes visited."""
        return set(self.path)
    
    @property
    def is_cycle(self) -> bool:
        """Check if it's a cycle (starts and ends at same node)."""
        return len(self.path) > 1 and self.path[0] == self.path[-1]
    
    def hash(self) -> str:
        """Get a hash of the solution for comparison."""
        data = json.dumps({"path": self.path, "cost": self.cost}, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()[:16]


@dataclass
class SolverResult:
    """
    Result from running a solver.
    
    Has the solution (if found), timing info, and various stats
    about how the solver ran.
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
        """Did we find a valid solution?"""
        return (
            self.status == SolverStatus.COMPLETED
            and self.solution is not None
            and self.solution.is_valid
        )
    
    @property
    def best_cost(self) -> Optional[float]:
        """Best cost found, or None if no solution."""
        return self.solution.cost if self.solution else None
    
    def summary(self) -> Dict[str, Any]:
        """Get a summary dict for logging."""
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
    Resource limits for the solver.
    
    Can limit by time, iterations, nodes explored, or solutions found.
    Solver stops when any limit is hit.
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
        """Check if any limit has been reached."""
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
    """Describes a solver parameter."""
    name: str
    type: type
    default: Any
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    choices: Optional[List[Any]] = None
    description: str = ""
    
    def validate(self, value: Any) -> bool:
        """Check if a value is valid for this param."""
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
"""Progress callback: (progress_fraction, current_best)"""

EventCallback = Callable[["Event"], None]
"""Event callback"""

StopCondition = Callable[[SolverResult], bool]
"""Custom stop condition - return True to stop"""
