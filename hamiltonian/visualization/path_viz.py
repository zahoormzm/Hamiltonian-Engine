"""
Path visualization utilities.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from hamilton.graph.base import GraphBase
    from hamilton.core.types import PathSolution


class PathVisualizer:
    """Visualize path solutions and their evolution."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 5)):
        self.figsize = figsize
    
    def plot_path_order(
        self,
        graph: "GraphBase",
        solution: "PathSolution",
        title: str = "Path Visit Order",
        save_path: Optional[str] = None,
    ) -> Any:
        """Plot nodes in visit order with edge costs."""
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        path = solution.path
        n = len(path)
        
        # Plot nodes as a sequence
        for i, node in enumerate(path):
            color = '#3498db' if i == 0 or i == n - 1 else '#2ecc71'
            ax.scatter(i, 0, s=500, c=color, zorder=3, edgecolors='#2c3e50', linewidth=2)
            ax.text(i, 0, str(node), ha='center', va='center', fontsize=10, fontweight='bold', zorder=4)
        
        # Draw edges with costs
        for i in range(n - 1):
            ax.annotate('', xy=(i + 1, 0), xytext=(i, 0),
                       arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=2))
            
            if graph.has_edge(path[i], path[i + 1]):
                cost = graph.get_edge_weight(path[i], path[i + 1])
                ax.text(i + 0.5, 0.15, f"{cost:.1f}", ha='center', fontsize=8, color='#7f8c8d')
        
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(-0.5, 0.5)
        ax.axis('off')
        
        ax.set_title(f"{title}\nTotal Cost: {solution.cost:.2f}", fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return fig
    
    def compare_paths(
        self,
        graph: "GraphBase",
        solutions: Dict[str, "PathSolution"],
        title: str = "Path Comparison",
        save_path: Optional[str] = None,
    ) -> Any:
        """Compare multiple solutions side by side."""
        import matplotlib.pyplot as plt
        
        n_solutions = len(solutions)
        fig, axes = plt.subplots(1, n_solutions, figsize=(6 * n_solutions, 4))
        
        if n_solutions == 1:
            axes = [axes]
        
        for ax, (name, solution) in zip(axes, solutions.items()):
            path = solution.path
            n = len(path)
            
            for i, node in enumerate(path):
                color = '#3498db' if i == 0 or i == n - 1 else '#2ecc71'
                ax.scatter(i % 10, -(i // 10), s=300, c=color, zorder=3)
                ax.text(i % 10, -(i // 10), str(node), ha='center', va='center', fontsize=8)
            
            ax.set_title(f"{name}\nCost: {solution.cost:.2f}")
            ax.axis('off')
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return fig
    
    def plot_path_quality(
        self,
        costs: Dict[str, List[float]],
        title: str = "Solution Quality Distribution",
        save_path: Optional[str] = None,
    ) -> Any:
        """Plot distribution of solution costs by solver."""
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        positions = range(len(costs))
        labels = list(costs.keys())
        data = [costs[label] for label in labels]
        
        bp = ax.boxplot(data, positions=positions, patch_artist=True)
        
        colors = plt.cm.Set3(range(len(labels)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel('Solution Cost')
        ax.set_title(title)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return fig
