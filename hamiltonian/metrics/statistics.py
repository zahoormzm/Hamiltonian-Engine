"""
Statistical analysis for experiment results.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from hamilton.metrics.collectors import RunMetrics


@dataclass
class DistributionStats:
    """Summary statistics for a distribution."""
    count: int
    mean: float
    std: float
    min: float
    max: float
    median: float
    q1: float
    q3: float
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "count": self.count,
            "mean": self.mean,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "median": self.median,
            "q1": self.q1,
            "q3": self.q3,
        }


class StatisticalAnalysis:
    """Statistical analysis utilities for experiment results."""
    
    @staticmethod
    def compute_stats(values: List[float]) -> Optional[DistributionStats]:
        """Compute summary statistics for a list of values."""
        if not values:
            return None
        
        n = len(values)
        sorted_vals = sorted(values)
        
        mean = sum(values) / n
        variance = sum((x - mean) ** 2 for x in values) / n if n > 1 else 0
        std = math.sqrt(variance)
        
        median = sorted_vals[n // 2] if n % 2 else (sorted_vals[n//2 - 1] + sorted_vals[n//2]) / 2
        q1_idx = n // 4
        q3_idx = 3 * n // 4
        
        return DistributionStats(
            count=n,
            mean=mean,
            std=std,
            min=sorted_vals[0],
            max=sorted_vals[-1],
            median=median,
            q1=sorted_vals[q1_idx],
            q3=sorted_vals[q3_idx],
        )
    
    @staticmethod
    def compare_solvers(runs: List[RunMetrics]) -> Dict[str, Dict[str, Any]]:
        """Compare solver performance from multiple runs."""
        by_solver: Dict[str, List[RunMetrics]] = {}
        for run in runs:
            by_solver.setdefault(run.solver_name, []).append(run)
        
        comparison = {}
        for solver, solver_runs in by_solver.items():
            runtimes = [r.runtime_seconds for r in solver_runs]
            costs = [r.solution_cost for r in solver_runs if r.solution_cost is not None]
            success_count = sum(1 for r in solver_runs if r.success)
            
            comparison[solver] = {
                "runs": len(solver_runs),
                "success_rate": success_count / len(solver_runs),
                "runtime_stats": StatisticalAnalysis.compute_stats(runtimes).to_dict() if runtimes else None,
                "cost_stats": StatisticalAnalysis.compute_stats(costs).to_dict() if costs else None,
                "avg_iterations": sum(r.iterations for r in solver_runs) / len(solver_runs),
            }
        
        return comparison
    
    @staticmethod
    def rank_solvers(runs: List[RunMetrics], metric: str = "cost") -> List[Tuple[str, float]]:
        """Rank solvers by average metric performance."""
        comparison = StatisticalAnalysis.compare_solvers(runs)
        
        ranks = []
        for solver, stats in comparison.items():
            if metric == "cost" and stats["cost_stats"]:
                value = stats["cost_stats"]["mean"]
            elif metric == "runtime" and stats["runtime_stats"]:
                value = stats["runtime_stats"]["mean"]
            elif metric == "success":
                value = -stats["success_rate"]  # Negate for ascending sort
            else:
                continue
            ranks.append((solver, value))
        
        return sorted(ranks, key=lambda x: x[1])
    
    @staticmethod
    def confidence_interval(values: List[float], confidence: float = 0.95) -> Tuple[float, float]:
        """Compute confidence interval for the mean."""
        if len(values) < 2:
            return (values[0], values[0]) if values else (0, 0)
        
        n = len(values)
        mean = sum(values) / n
        std = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
        
        # Z-score for common confidence levels
        z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
        z = z_scores.get(confidence, 1.96)
        
        margin = z * std / math.sqrt(n)
        return (mean - margin, mean + margin)
    
    @staticmethod
    def wilcoxon_rank_sum(x: List[float], y: List[float]) -> Tuple[float, float]:
        """
        Simple Wilcoxon rank-sum test (Mann-Whitney U).
        Returns (U statistic, approximate p-value).
        """
        if not x or not y:
            return (0.0, 1.0)
        
        # Combine and rank
        combined = [(v, 'x') for v in x] + [(v, 'y') for v in y]
        combined.sort(key=lambda t: t[0])
        
        ranks = {}
        for i, (v, group) in enumerate(combined, 1):
            ranks.setdefault(group, []).append(i)
        
        # U statistic
        r1 = sum(ranks.get('x', []))
        n1, n2 = len(x), len(y)
        u1 = r1 - n1 * (n1 + 1) / 2
        
        # Normal approximation for p-value
        mu = n1 * n2 / 2
        sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
        
        if sigma == 0:
            return (u1, 1.0)
        
        z = (u1 - mu) / sigma
        
        # Approximate p-value using standard normal CDF
        p = 0.5 * (1 + math.erf(-abs(z) / math.sqrt(2))) * 2
        
        return (u1, p)
