"""
Solver base class and registry.

All solvers inherit from the Solver class and implement _solve().
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type, TYPE_CHECKING
import time
import random

from hamilton.core.types import Budget, ParameterSpec, PathSolution, SolverResult, SolverStatus
from hamilton.core.events import EventEmitter, EventType

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


class Solver(ABC):
    """
    Base class for solvers.
    
    Subclasses need to implement:
    - _solve(): the actual solving logic
    - get_parameters(): list of parameter specs
    - name property
    """
    
    def __init__(self, seed: Optional[int] = None):
        self._seed = seed
        self._rng = random.Random(seed)
        self._params: Dict[str, Any] = {}
        self._emitter = EventEmitter()
        
        # set defaults
        for spec in self.get_parameters():
            self._params[spec.name] = spec.default
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Solver name."""
        pass
    
    @property
    def description(self) -> str:
        """Optional description."""
        return f"{self.name} solver"
    
    @abstractmethod
    def get_parameters(self) -> List[ParameterSpec]:
        """Return parameter specs for this solver."""
        pass
    
    @abstractmethod
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        """The actual solving logic - implement this in subclasses."""
        pass
    
    def set_parameters(self, **kwargs: Any) -> None:
        """Set solver parameters."""
        specs = {s.name: s for s in self.get_parameters()}
        for name, value in kwargs.items():
            if name in specs:
                if specs[name].validate(value):
                    self._params[name] = value
                else:
                    raise ValueError(f"Invalid value for {name}: {value}")
    
    def get_parameter(self, name: str) -> Any:
        """Get a parameter value."""
        return self._params.get(name)
    
    def set_seed(self, seed: int) -> None:
        """Set random seed."""
        self._seed = seed
        self._rng = random.Random(seed)
    
    @property
    def emitter(self) -> EventEmitter:
        """Get event emitter for subscribing to events."""
        return self._emitter
    
    def solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        """
        Solve the problem within budget.
        
        This handles timing and error handling, then calls _solve().
        """
        self._emitter = EventEmitter(solver_id=self.name)
        self._emitter.start()
        
        start_time = time.perf_counter()
        
        try:
            result = self._solve(problem, budget)
            result.parameters = self._params.copy()
            result.seed = self._seed
            
            if result.solution and not result.solution.is_valid:
                is_valid, _ = problem.validate_solution(result.solution)
                result.solution.is_valid = is_valid
            
        except Exception as e:
            self._emitter.emit(EventType.ERROR, {"error": str(e)})
            result = SolverResult(
                solution=None,
                status=SolverStatus.FAILED,
                runtime_seconds=time.perf_counter() - start_time,
            )
        finally:
            self._emitter.end()
            result.runtime_seconds = time.perf_counter() - start_time
            result.events = self._emitter.get_events()
        
        return result
    
    def supports_streaming(self) -> bool:
        """Whether this solver supports event streaming."""
        return True
    
    def copy(self) -> Solver:
        """Make a copy with same params."""
        new_solver = self.__class__(seed=self._seed)
        new_solver.set_parameters(**self._params)
        return new_solver


class SolverRegistry:
    """
    Registry for solvers.
    
    Register solvers by name so they can be looked up later.
    """
    
    _solvers: Dict[str, Type[Solver]] = {}
    
    @classmethod
    def register(cls, name: str, solver_class: Type[Solver]) -> None:
        """Register a solver class."""
        cls._solvers[name.lower()] = solver_class
    
    @classmethod
    def get(cls, name: str, **kwargs: Any) -> Solver:
        """Get a solver instance by name."""
        name = name.lower()
        if name not in cls._solvers:
            raise ValueError(f"Unknown solver: {name}. Available: {cls.list_solvers()}")
        return cls._solvers[name](**kwargs)
    
    @classmethod
    def list_solvers(cls) -> List[str]:
        """List registered solver names."""
        return list(cls._solvers.keys())
    
    @classmethod
    def get_info(cls, name: str) -> Dict[str, Any]:
        """Get info about a solver."""
        solver = cls.get(name)
        return {
            "name": solver.name,
            "description": solver.description,
            "parameters": [
                {"name": p.name, "type": p.type.__name__, "default": p.default, "description": p.description}
                for p in solver.get_parameters()
            ],
        }


def register_solver(name: str) -> Callable[[Type[Solver]], Type[Solver]]:
    """Decorator to register a solver."""
    def decorator(solver_class: Type[Solver]) -> Type[Solver]:
        SolverRegistry.register(name, solver_class)
        return solver_class
    return decorator
