"""
Event system for solver instrumentation.

This module provides a flexible event emission and collection system
that enables detailed observation of solver behavior without coupling
solvers to visualization or logging concerns.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set
from threading import Lock
import json
from collections import defaultdict


class EventType(Enum):
    """Types of events emitted by solvers."""
    
    # Search events
    NODE_EXPANDED = auto()
    NODE_PRUNED = auto()
    BACKTRACK = auto()
    BRANCH = auto()
    
    # Solution events
    SOLUTION_FOUND = auto()
    SOLUTION_IMPROVED = auto()
    SOLUTION_REJECTED = auto()
    
    # Population events (for evolutionary algorithms)
    GENERATION_START = auto()
    GENERATION_END = auto()
    POPULATION_DIVERSITY = auto()
    MUTATION = auto()
    CROSSOVER = auto()
    SELECTION = auto()
    
    # Optimization events
    COST_UPDATE = auto()
    BOUND_UPDATE = auto()
    STAGNATION_DETECTED = auto()
    RESTART = auto()
    
    # Temperature/annealing events
    TEMPERATURE_UPDATE = auto()
    ACCEPTANCE = auto()
    REJECTION = auto()
    
    # Ant colony events
    PHEROMONE_UPDATE = auto()
    ANT_COMPLETED = auto()
    
    # Search tree events
    BEAM_PRUNE = auto()
    ROLLOUT_START = auto()
    ROLLOUT_END = auto()
    
    # Lifecycle events
    SOLVER_START = auto()
    SOLVER_END = auto()
    ITERATION_START = auto()
    ITERATION_END = auto()
    CHECKPOINT = auto()
    
    # Error events
    ERROR = auto()
    WARNING = auto()


@dataclass
class Event:
    """
    A structured event emitted during solver execution.
    
    Attributes:
        event_type: Category of the event
        timestamp: When the event occurred (seconds since solver start)
        data: Event-specific payload
        iteration: Current iteration/generation number
        solver_id: Identifier of the emitting solver
    """
    event_type: EventType
    timestamp: float
    data: Dict[str, Any] = field(default_factory=dict)
    iteration: int = 0
    solver_id: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "type": self.event_type.name,
            "timestamp": self.timestamp,
            "data": self.data,
            "iteration": self.iteration,
            "solver_id": self.solver_id,
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Event:
        """Create from dictionary."""
        return cls(
            event_type=EventType[d["type"]],
            timestamp=d["timestamp"],
            data=d.get("data", {}),
            iteration=d.get("iteration", 0),
            solver_id=d.get("solver_id", ""),
        )
    
    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict())


EventCallback = Callable[[Event], None]


class EventEmitter:
    """
    Thread-safe event emitter for solvers.
    
    Provides pub/sub functionality for solver events, enabling
    decoupled instrumentation, logging, and visualization.
    
    Example:
        >>> emitter = EventEmitter("my_solver")
        >>> emitter.subscribe(EventType.SOLUTION_FOUND, lambda e: print(e))
        >>> emitter.emit(EventType.SOLUTION_FOUND, {"cost": 42.0})
    """
    
    def __init__(self, solver_id: str = ""):
        """
        Initialize the event emitter.
        
        Args:
            solver_id: Unique identifier for this solver instance
        """
        self.solver_id = solver_id
        self._subscribers: Dict[EventType, List[EventCallback]] = defaultdict(list)
        self._global_subscribers: List[EventCallback] = []
        self._event_log: List[Event] = []
        self._lock = Lock()
        self._start_time: Optional[float] = None
        self._iteration: int = 0
        self._logging_enabled: bool = True
        self._paused: bool = False
    
    def start(self) -> None:
        """Mark the start of solver execution."""
        self._start_time = time.perf_counter()
        self._iteration = 0
        self.emit(EventType.SOLVER_START)
    
    def end(self) -> None:
        """Mark the end of solver execution."""
        self.emit(EventType.SOLVER_END)
    
    @property
    def elapsed(self) -> float:
        """Seconds elapsed since start."""
        if self._start_time is None:
            return 0.0
        return time.perf_counter() - self._start_time
    
    def set_iteration(self, iteration: int) -> None:
        """Update the current iteration number."""
        self._iteration = iteration
    
    def subscribe(
        self,
        event_type: Optional[EventType] = None,
        callback: Optional[EventCallback] = None,
    ) -> None:
        """
        Subscribe to events.
        
        Args:
            event_type: Specific event type to subscribe to, or None for all
            callback: Function to call when event is emitted
        """
        if callback is None:
            return
        
        with self._lock:
            if event_type is None:
                self._global_subscribers.append(callback)
            else:
                self._subscribers[event_type].append(callback)
    
    def unsubscribe(
        self,
        event_type: Optional[EventType] = None,
        callback: Optional[EventCallback] = None,
    ) -> None:
        """
        Unsubscribe from events.
        
        Args:
            event_type: Specific event type, or None for global
            callback: The callback to remove
        """
        if callback is None:
            return
        
        with self._lock:
            if event_type is None:
                if callback in self._global_subscribers:
                    self._global_subscribers.remove(callback)
            else:
                if callback in self._subscribers[event_type]:
                    self._subscribers[event_type].remove(callback)
    
    def emit(
        self,
        event_type: EventType,
        data: Optional[Dict[str, Any]] = None,
    ) -> Event:
        """
        Emit an event.
        
        Args:
            event_type: Type of event
            data: Event payload
            
        Returns:
            The created event
        """
        if self._paused:
            return Event(event_type, 0.0)
        
        event = Event(
            event_type=event_type,
            timestamp=self.elapsed,
            data=data or {},
            iteration=self._iteration,
            solver_id=self.solver_id,
        )
        
        with self._lock:
            # Log the event
            if self._logging_enabled:
                self._event_log.append(event)
            
            # Notify subscribers
            callbacks = (
                self._subscribers.get(event_type, []) + 
                self._global_subscribers
            )
        
        # Call callbacks outside lock to prevent deadlocks
        for callback in callbacks:
            try:
                callback(event)
            except Exception as e:
                # Don't let callback errors crash the solver
                pass
        
        return event
    
    def pause(self) -> None:
        """Pause event emission."""
        self._paused = True
    
    def resume(self) -> None:
        """Resume event emission."""
        self._paused = False
    
    def enable_logging(self, enabled: bool = True) -> None:
        """Enable or disable event logging."""
        self._logging_enabled = enabled
    
    def get_events(
        self,
        event_types: Optional[Set[EventType]] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> List[Event]:
        """
        Get logged events with optional filtering.
        
        Args:
            event_types: Set of types to include, or None for all
            start_time: Minimum timestamp
            end_time: Maximum timestamp
            
        Returns:
            List of matching events
        """
        with self._lock:
            events = self._event_log.copy()
        
        if event_types is not None:
            events = [e for e in events if e.event_type in event_types]
        if start_time is not None:
            events = [e for e in events if e.timestamp >= start_time]
        if end_time is not None:
            events = [e for e in events if e.timestamp <= end_time]
        
        return events
    
    def clear_log(self) -> None:
        """Clear the event log."""
        with self._lock:
            self._event_log.clear()
    
    def event_count(self, event_type: Optional[EventType] = None) -> int:
        """Count logged events of a given type."""
        with self._lock:
            if event_type is None:
                return len(self._event_log)
            return sum(1 for e in self._event_log if e.event_type == event_type)
    
    def export_log(self) -> List[Dict[str, Any]]:
        """Export the event log as a list of dicts."""
        with self._lock:
            return [e.to_dict() for e in self._event_log]
    
    def export_json(self) -> str:
        """Export the event log as JSON."""
        return json.dumps(self.export_log(), indent=2)


class EventAggregator:
    """
    Aggregates events from multiple solvers for comparison.
    """
    
    def __init__(self):
        self._emitters: Dict[str, EventEmitter] = {}
        self._lock = Lock()
    
    def register(self, emitter: EventEmitter) -> None:
        """Register an event emitter."""
        with self._lock:
            self._emitters[emitter.solver_id] = emitter
    
    def unregister(self, solver_id: str) -> None:
        """Unregister an emitter by solver ID."""
        with self._lock:
            self._emitters.pop(solver_id, None)
    
    def get_all_events(self) -> Dict[str, List[Event]]:
        """Get events from all registered emitters."""
        with self._lock:
            return {
                sid: emitter.get_events()
                for sid, emitter in self._emitters.items()
            }
    
    def get_timeline(self) -> List[Event]:
        """Get all events in chronological order."""
        all_events = []
        with self._lock:
            for emitter in self._emitters.values():
                all_events.extend(emitter.get_events())
        return sorted(all_events, key=lambda e: e.timestamp)
