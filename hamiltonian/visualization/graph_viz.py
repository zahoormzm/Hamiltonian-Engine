"""
Graph visualization utilities.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
import math

if TYPE_CHECKING:
    from hamilton.graph.base import GraphBase
    from hamilton.core.types import PathSolution


class GraphVisualizer:
    """
    Visualize graphs using matplotlib.
    """
    
    def __init__(
        self,
        figsize: Tuple[int, int] = (10, 8),
        dpi: int = 100,
        node_size: int = 300,
        edge_width: float = 1.0,
        font_size: int = 10,
    ):
        self.figsize = figsize
        self.dpi = dpi
        self.node_size = node_size
        self.edge_width = edge_width
        self.font_size = font_size
    
    def _compute_layout(self, graph: "GraphBase") -> Dict[Any, Tuple[float, float]]:
        """Compute node positions. Use stored positions or spring layout."""
        # FIXME: should implement proper force-directed layout
        # Currently just using circular as fallback which looks ugly for large graphs
        positions = {}
        
        # Try to use stored positions
        for node in graph.nodes():
            data = graph.get_node_data(node)
            if data and data.position:
                positions[node] = (data.position[0], data.position[1])
        
        if len(positions) == graph.num_nodes:
            return positions
        
        # Fall back to circular layout
        nodes = list(graph.nodes())
        n = len(nodes)
        for i, node in enumerate(nodes):
            if node not in positions:
                angle = 2 * math.pi * i / n
                positions[node] = (math.cos(angle), math.sin(angle))
        
        return positions
    
    def plot(
        self,
        graph: "GraphBase",
        path: Optional["PathSolution"] = None,
        title: str = "",
        show_weights: bool = False,
        highlight_nodes: Optional[List] = None,
        save_path: Optional[str] = None,
    ) -> Any:
        """
        Plot a graph with optional path highlighting.
        
        Returns matplotlib figure.
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        positions = self._compute_layout(graph)
        
        # Draw edges
        for source, target in graph.edges():
            if source in positions and target in positions:
                x1, y1 = positions[source]
                x2, y2 = positions[target]
                
                # Check if edge is in path
                in_path = False
                if path:
                    for i in range(len(path.path) - 1):
                        if (path.path[i] == source and path.path[i + 1] == target) or \
                           (path.path[i] == target and path.path[i + 1] == source):
                            in_path = True
                            break
                
                color = '#e74c3c' if in_path else '#bdc3c7'
                width = self.edge_width * 2 if in_path else self.edge_width
                zorder = 2 if in_path else 1
                
                ax.plot([x1, x2], [y1, y2], color=color, linewidth=width, zorder=zorder)
                
                # Show weights
                if show_weights:
                    weight = graph.get_edge_weight(source, target)
                    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                    ax.text(mx, my, f"{weight:.1f}", fontsize=8, ha='center', va='center')
        
        # Draw nodes
        highlight_set = set(highlight_nodes or [])
        path_nodes = set(path.path) if path else set()
        
        for node in graph.nodes():
            if node not in positions:
                continue
            
            x, y = positions[node]
            
            if node in highlight_set:
                color = '#9b59b6'
            elif node in path_nodes:
                color = '#3498db'
            else:
                color = '#ecf0f1'
            
            circle = plt.Circle((x, y), 0.05, color=color, ec='#2c3e50', linewidth=1.5, zorder=3)
            ax.add_patch(circle)
            
            ax.text(x, y, str(node), fontsize=self.font_size, ha='center', va='center', zorder=4)
        
        ax.set_aspect('equal')
        ax.axis('off')
        
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_adjacency_matrix(
        self,
        graph: "GraphBase",
        title: str = "Adjacency Matrix",
        save_path: Optional[str] = None,
    ) -> Any:
        """Plot the adjacency matrix as a heatmap."""
        import matplotlib.pyplot as plt
        import numpy as np
        
        nodes = list(graph.nodes())
        n = len(nodes)
        node_idx = {node: i for i, node in enumerate(nodes)}
        
        matrix = np.zeros((n, n))
        for source, target in graph.edges():
            i, j = node_idx[source], node_idx[target]
            matrix[i, j] = graph.get_edge_weight(source, target)
            if not graph.is_directed:
                matrix[j, i] = matrix[i, j]
        
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        im = ax.imshow(matrix, cmap='YlOrRd')
        
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(nodes, rotation=45, ha='right')
        ax.set_yticklabels(nodes)
        
        plt.colorbar(im, ax=ax, label='Weight')
        ax.set_title(title)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
