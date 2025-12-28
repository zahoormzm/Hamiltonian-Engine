"""
Geometric graph representation for spatial graphs.

Nodes have positions in ℝ² or ℝ³, edges based on distance.
"""

from __future__ import annotations
from typing import Any, Dict, Iterator, List, Optional, Tuple
import math

from hamilton.core.types import EdgeData, EdgeId, GraphType, NodeData, NodeId, Position, Weight
from hamilton.graph.adjacency_list import AdjacencyListGraph


class GeometricGraph(AdjacencyListGraph):
    """
    Graph with nodes embedded in Euclidean space.
    
    Features:
    - Automatic edge weights from Euclidean distance
    - k-nearest neighbor construction
    - Radius-based edge generation
    - Spatial queries
    """
    
    def __init__(self, directed: bool = False, dimensions: int = 2):
        super().__init__(directed=directed)
        self._dimensions = dimensions
    
    @property
    def graph_type(self) -> GraphType:
        return GraphType.GEOMETRIC
    
    @property
    def dimensions(self) -> int:
        return self._dimensions
    
    def add_node(self, node: NodeId, weight: Weight = 1.0, position: Optional[Position] = None, **attrs: Any) -> GeometricGraph:
        if position is None:
            position = tuple(0.0 for _ in range(self._dimensions))
        elif len(position) != self._dimensions:
            raise ValueError(f"Position must have {self._dimensions} dimensions")
        super().add_node(node, weight=weight, position=position, **attrs)
        return self
    
    def get_position(self, node: NodeId) -> Optional[Position]:
        data = self.get_node_data(node)
        return data.position if data else None
    
    def set_position(self, node: NodeId, position: Position) -> GeometricGraph:
        if node not in self._nodes:
            self.add_node(node, position=position)
        else:
            data = self._nodes[node]
            self._nodes[node] = NodeData(id=node, weight=data.weight, position=position, attributes=data.attributes)
        return self
    
    def distance(self, node1: NodeId, node2: NodeId) -> float:
        pos1, pos2 = self.get_position(node1), self.get_position(node2)
        if pos1 is None or pos2 is None:
            return float('inf')
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(pos1, pos2)))
    
    def add_edge_with_distance(self, source: NodeId, target: NodeId, **attrs: Any) -> GeometricGraph:
        """Add edge with weight = Euclidean distance."""
        weight = self.distance(source, target)
        self.add_edge(source, target, weight=weight, **attrs)
        return self
    
    def connect_within_radius(self, radius: float) -> GeometricGraph:
        """Connect all node pairs within the given radius."""
        nodes = self.node_list()
        for i, n1 in enumerate(nodes):
            for n2 in nodes[i + 1:]:
                if self.distance(n1, n2) <= radius:
                    self.add_edge_with_distance(n1, n2)
        return self
    
    def connect_k_nearest(self, k: int) -> GeometricGraph:
        """Connect each node to its k nearest neighbors."""
        nodes = self.node_list()
        for node in nodes:
            distances = [(n, self.distance(node, n)) for n in nodes if n != node]
            distances.sort(key=lambda x: x[1])
            for neighbor, _ in distances[:k]:
                self.add_edge_with_distance(node, neighbor)
        return self
    
    def bounding_box(self) -> Tuple[Position, Position]:
        """Return (min_corner, max_corner) of bounding box."""
        positions = [self.get_position(n) for n in self.nodes()]
        positions = [p for p in positions if p is not None]
        if not positions:
            zeros = tuple(0.0 for _ in range(self._dimensions))
            return zeros, zeros
        mins = tuple(min(p[d] for p in positions) for d in range(self._dimensions))
        maxs = tuple(max(p[d] for p in positions) for d in range(self._dimensions))
        return mins, maxs
    
    def nodes_in_radius(self, center: Position, radius: float) -> List[NodeId]:
        """Find all nodes within radius of a point."""
        result = []
        for node in self.nodes():
            pos = self.get_position(node)
            if pos:
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(center, pos)))
                if dist <= radius:
                    result.append(node)
        return result
    
    @classmethod
    def from_positions(cls, positions: Dict[NodeId, Position], radius: Optional[float] = None, k: Optional[int] = None) -> GeometricGraph:
        """Create graph from node positions with optional connectivity."""
        if not positions:
            return cls()
        dims = len(next(iter(positions.values())))
        graph = cls(dimensions=dims)
        for node, pos in positions.items():
            graph.add_node(node, position=pos)
        if radius is not None:
            graph.connect_within_radius(radius)
        elif k is not None:
            graph.connect_k_nearest(k)
        return graph
    
    @classmethod
    def random_geometric(cls, n: int, radius: float, dimensions: int = 2, seed: Optional[int] = None) -> GeometricGraph:
        """Generate random geometric graph with n nodes in unit hypercube."""
        import random
        if seed is not None:
            random.seed(seed)
        graph = cls(dimensions=dimensions)
        for i in range(n):
            pos = tuple(random.random() for _ in range(dimensions))
            graph.add_node(i, position=pos)
        graph.connect_within_radius(radius)
        return graph
