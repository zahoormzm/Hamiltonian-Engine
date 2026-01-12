"""
Metric collection for solver runs.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time
import tracemalloc

from hamilton.core.types import SolverResult


@dataclass
class RunMetrics:
    """Metrics for a single solver run."""
    solver_name: str
    graph_id: str
    runtime_seconds: float
    peak_memory_mb: float
    solution_cost: Optional[float]
    solution_valid: bool
    nodes_expanded: int
    iterations: int
    convergence_rate: float  # Improvement per second
    success: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


class MetricCollector:
    """Collects and aggregates metrics from solver runs."""
    
    def __init__(self):
        self._runs: List[RunMetrics] = []
        self._active_start: float = 0
        self._memory_tracking = False
    
    def start_run(self, solver_name: str, graph_id: str) -> None:
        """Start tracking a new run."""
        self._active_start = time.perf_counter()
        if not self._memory_tracking:
            try:
                tracemalloc.start()
                self._memory_tracking = True
            except:
                pass
    
    def end_run(self, solver_name: str, graph_id: str, result: SolverResult) -> RunMetrics:
        """End tracking and record metrics."""
        runtime = time.perf_counter() - self._active_start
        
        # Memory
        peak_memory = 0.0
        if self._memory_tracking:
            try:
                _, peak = tracemalloc.get_traced_memory()
                peak_memory = peak / (1024 * 1024)
                tracemalloc.stop()
                self._memory_tracking = False
            except:
                pass
        
        # Convergence rate
        convergence_rate = 0.0
        if result.convergence_history and len(result.convergence_history) > 1:
            first_cost = result.convergence_history[0][1]
            last_cost = result.convergence_history[-1][1]
            if first_cost > 0 and runtime > 0:
                convergence_rate = (first_cost - last_cost) / runtime
        
        metrics = RunMetrics(
            solver_name=solver_name,
            graph_id=graph_id,
            runtime_seconds=runtime,
            peak_memory_mb=peak_memory,
            solution_cost=result.solution.cost if result.solution else None,
            solution_valid=result.success,
            nodes_expanded=result.nodes_expanded,
            iterations=result.iterations,
            convergence_rate=convergence_rate,
            success=result.success,
            metadata={"status": result.status.name},
        )
        
        self._runs.append(metrics)
        return metrics
    
    def get_runs(self, solver: Optional[str] = None, graph: Optional[str] = None) -> List[RunMetrics]:
        """Get runs, optionally filtered."""
        runs = self._runs
        if solver:
            runs = [r for r in runs if r.solver_name == solver]
        if graph:
            runs = [r for r in runs if r.graph_id == graph]
        return runs
    
    def summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self._runs:
            return {}
        
        runtimes = [r.runtime_seconds for r in self._runs]
        costs = [r.solution_cost for r in self._runs if r.solution_cost is not None]
        success_count = sum(1 for r in self._runs if r.success)
        
        return {
            "total_runs": len(self._runs),
            "success_rate": success_count / len(self._runs),
            "avg_runtime": sum(runtimes) / len(runtimes),
            "min_runtime": min(runtimes),
            "max_runtime": max(runtimes),
            "avg_cost": sum(costs) / len(costs) if costs else None,
            "min_cost": min(costs) if costs else None,
            "solvers": list(set(r.solver_name for r in self._runs)),
        }
    
    def clear(self) -> None:
        """Clear all recorded runs."""
        self._runs.clear()
