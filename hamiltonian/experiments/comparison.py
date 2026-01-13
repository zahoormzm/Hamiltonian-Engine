"""
Solver comparison utilities.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from hamilton.metrics.collectors import RunMetrics
from hamilton.metrics.statistics import StatisticalAnalysis


class SolverComparison:
    """Utilities for comparing solver performance."""
    
    def __init__(self, runs: List[RunMetrics]):
        self.runs = runs
        self._by_solver: Dict[str, List[RunMetrics]] = {}
        for run in runs:
            self._by_solver.setdefault(run.solver_name, []).append(run)
    
    @property
    def solvers(self) -> List[str]:
        return list(self._by_solver.keys())
    
    def get_stats(self, solver: str) -> Dict[str, Any]:
        """Get statistics for a specific solver."""
        runs = self._by_solver.get(solver, [])
        if not runs:
            return {}
        
        costs = [r.solution_cost for r in runs if r.solution_cost is not None]
        runtimes = [r.runtime_seconds for r in runs]
        
        return {
            "runs": len(runs),
            "success_rate": sum(1 for r in runs if r.success) / len(runs),
            "cost_stats": StatisticalAnalysis.compute_stats(costs).to_dict() if costs else None,
            "runtime_stats": StatisticalAnalysis.compute_stats(runtimes).to_dict(),
        }
    
    def rank_by(self, metric: str = "cost") -> List[Tuple[str, float]]:
        """Rank solvers by metric."""
        return StatisticalAnalysis.rank_solvers(self.runs, metric)
    
    def pairwise_comparison(self, solver1: str, solver2: str, metric: str = "cost") -> Dict[str, Any]:
        """Compare two solvers statistically."""
        runs1 = self._by_solver.get(solver1, [])
        runs2 = self._by_solver.get(solver2, [])
        
        if metric == "cost":
            values1 = [r.solution_cost for r in runs1 if r.solution_cost is not None]
            values2 = [r.solution_cost for r in runs2 if r.solution_cost is not None]
        else:
            values1 = [r.runtime_seconds for r in runs1]
            values2 = [r.runtime_seconds for r in runs2]
        
        u_stat, p_value = StatisticalAnalysis.wilcoxon_rank_sum(values1, values2)
        
        mean1 = sum(values1) / len(values1) if values1 else 0
        mean2 = sum(values2) / len(values2) if values2 else 0
        
        return {
            "solver1": solver1,
            "solver2": solver2,
            "metric": metric,
            "mean1": mean1,
            "mean2": mean2,
            "difference": mean1 - mean2,
            "u_statistic": u_stat,
            "p_value": p_value,
            "significant": p_value < 0.05,
            "better": solver1 if mean1 < mean2 else solver2,
        }
    
    def all_pairwise(self, metric: str = "cost") -> List[Dict[str, Any]]:
        """Compare all solver pairs."""
        solvers = self.solvers
        comparisons = []
        
        for i, s1 in enumerate(solvers):
            for s2 in solvers[i + 1:]:
                comparisons.append(self.pairwise_comparison(s1, s2, metric))
        
        return comparisons
    
    def summary_table(self) -> str:
        """Generate a text summary table."""
        lines = [
            f"{'Solver':<20} {'Runs':<6} {'Success':<8} {'Avg Cost':<12} {'Avg Time':<10}",
            "-" * 60,
        ]
        
        for solver in self.solvers:
            stats = self.get_stats(solver)
            cost = stats["cost_stats"]["mean"] if stats.get("cost_stats") else "N/A"
            time = stats["runtime_stats"]["mean"] if stats.get("runtime_stats") else "N/A"
            
            if isinstance(cost, float):
                cost = f"{cost:.2f}"
            if isinstance(time, float):
                time = f"{time:.3f}s"
            
            lines.append(
                f"{solver:<20} {stats['runs']:<6} {stats['success_rate']*100:.1f}%    "
                f"{cost:<12} {time:<10}"
            )
        
        return "\n".join(lines)
