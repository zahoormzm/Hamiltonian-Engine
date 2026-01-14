"""
Convergence curve plotting.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from hamilton.core.types import SolverResult


class ConvergencePlotter:
    """Plot solver convergence curves."""
    
    def __init__(self, figsize: Tuple[int, int] = (10, 6)):
        self.figsize = figsize
    
    def plot_single(
        self,
        result: "SolverResult",
        title: str = "Convergence Curve",
        save_path: Optional[str] = None,
    ) -> Any:
        """Plot convergence for a single solver run."""
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if result.convergence_history:
            times, costs = zip(*result.convergence_history)
            ax.plot(times, costs, 'o-', linewidth=2, markersize=6, color='#3498db')
            ax.fill_between(times, costs, alpha=0.2, color='#3498db')
        
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Solution Cost')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return fig
    
    def plot_comparison(
        self,
        results: Dict[str, "SolverResult"],
        title: str = "Solver Convergence Comparison",
        save_path: Optional[str] = None,
    ) -> Any:
        """Compare convergence of multiple solvers."""
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        colors = plt.cm.Set1(range(len(results)))
        
        for (name, result), color in zip(results.items(), colors):
            if result.convergence_history:
                times, costs = zip(*result.convergence_history)
                ax.plot(times, costs, 'o-', label=name, linewidth=2, markersize=5, color=color)
        
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Solution Cost')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return fig
    
    def plot_iteration_convergence(
        self,
        iteration_costs: Dict[str, List[float]],
        title: str = "Cost vs Iterations",
        save_path: Optional[str] = None,
    ) -> Any:
        """Plot cost evolution over iterations."""
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for name, costs in iteration_costs.items():
            ax.plot(range(len(costs)), costs, label=name, linewidth=2)
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Best Cost')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return fig
    
    def plot_runtime_vs_quality(
        self,
        runtimes: List[float],
        costs: List[float],
        labels: Optional[List[str]] = None,
        title: str = "Runtime vs Solution Quality",
        save_path: Optional[str] = None,
    ) -> Any:
        """Scatter plot of runtime vs solution quality."""
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        scatter = ax.scatter(runtimes, costs, s=100, c=range(len(runtimes)), cmap='viridis', alpha=0.7)
        
        if labels:
            for i, label in enumerate(labels):
                ax.annotate(label, (runtimes[i], costs[i]), textcoords="offset points",
                           xytext=(5, 5), fontsize=8)
        
        ax.set_xlabel('Runtime (seconds)')
        ax.set_ylabel('Solution Cost')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return fig
