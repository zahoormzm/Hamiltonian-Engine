"""
Adjacency list graph representation.

Optimized for sparse graphs with efficient neighbor iteration
and dynamic node/edge operations.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterator, List, Optional, Set

from hamilton.core.types import (
    EdgeData,
    EdgeId,
    GraphType,
    NodeData,
    NodeId,
    Position,
    Weight,
)
from hamilton.graph.base import GraphBase


class AdjacencyListGraph(GraphBase):
    """
    Graph representation using adjacency lists.
    
    Optimal for:
    - Sparse graphs (low edge density)
    - Dynamic graphs with frequent insertions/deletions
    - Algorithms that iterate over neighbors
    
    Space complexity: O(V + E)
    Neighbor iteration: O(degree)
    Edge lookup: O(degree)
    """
    
    def __init__(self, directed: bool = False):
        """
        Initialize an empty adjacency list graph.
        
        Args:
            directed: Whether edges are directed
        """
        self._directed = directed
        self._nodes: Dict[NodeId, NodeData] = {}
        self._adj: Dict[NodeId, Dict[NodeId, EdgeData]] = defaultdict(dict)
        self._pred: Dict[NodeId, Dict[NodeId, EdgeData]] = defaultdict(dict)
        self._num_edges = 0
    
    # =========================================================================
    # Properties
    # =========================================================================
    
    @property
    def graph_type(self) -> GraphType:
        return GraphType.ADJACENCY_LIST
    
    @property
    def is_directed(self) -> bool:
        return self._directed
    
    @property
    def is_weighted(self) -> bool:
        # Check if any edge has non-default weight
        for adj in self._adj.values():
            for edge_data in adj.values():
                if edge_data.weight != 1.0:
                    return True
        return False
    
    @property
    def num_nodes(self) -> int:
        return len(self._nodes)
    
    @property
    def num_edges(self) -> int:
        return self._num_edges
    
    # =========================================================================
    # Node Operations
    # =========================================================================
    
    def nodes(self) -> Iterator[NodeId]:
        return iter(self._nodes.keys())
    
    def has_node(self, node: NodeId) -> bool:
        return node in self._nodes
    
    def get_node_data(self, node: NodeId) -> Optional[NodeData]:
        return self._nodes.get(node)
    
    def add_node(
        self,
        node: NodeId,
        weight: Weight = 1.0,
        position: Optional[Position] = None,
        **attributes: Any,
    ) -> AdjacencyListGraph:
        """Add a node to the graph."""
        if node not in self._nodes:
            self._nodes[node] = NodeData(
                id=node,
                weight=weight,
                position=position,
                attributes=attributes,
            )
        else:
            # Update existing node
            self._nodes[node] = NodeData(
                id=node,
                weight=weight,
                position=position,
                attributes=attributes,
            )
        return self
    
    def remove_node(self, node: NodeId) -> AdjacencyListGraph:
        """Remove a node and all incident edges."""
        if node not in self._nodes:
            return self
        
        # Remove outgoing edges
        for target in list(self._adj[node].keys()):
            self.remove_edge(node, target)
        
        # Remove incoming edges
        for source in list(self._pred[node].keys()):
            self.remove_edge(source, node)
        
        # Remove node
        del self._nodes[node]
        if node in self._adj:
            del self._adj[node]
        if node in self._pred:
            del self._pred[node]
        
        return self
    
    # =========================================================================
    # Edge Operations
    # =========================================================================
    
    def edges(self) -> Iterator[EdgeId]:
        for source, targets in self._adj.items():
            for target in targets:
                yield (source, target)
    
    def has_edge(self, source: NodeId, target: NodeId) -> bool:
        return target in self._adj.get(source, {})
    
    def get_edge_data(self, source: NodeId, target: NodeId) -> Optional[EdgeData]:
        return self._adj.get(source, {}).get(target)
    
    def get_edge_weight(self, source: NodeId, target: NodeId) -> Weight:
        edge = self.get_edge_data(source, target)
        return edge.weight if edge else 1.0
    
    def add_edge(
        self,
        source: NodeId,
        target: NodeId,
        weight: Weight = 1.0,
        **attributes: Any,
    ) -> AdjacencyListGraph:
        """Add an edge to the graph."""
        # Auto-add nodes if they don't exist
        if source not in self._nodes:
            self.add_node(source)
        if target not in self._nodes:
            self.add_node(target)
        
        # Check if edge already exists
        is_new = target not in self._adj[source]
        
        # Create edge data
        edge_data = EdgeData(
            source=source,
            target=target,
            weight=weight,
            attributes=attributes,
        )
        
        # Add to adjacency
        self._adj[source][target] = edge_data
        self._pred[target][source] = edge_data
        
        # For undirected graphs, add reverse edge too
        if not self._directed:
            reverse_data = EdgeData(
                source=target,
                target=source,
                weight=weight,
                attributes=attributes,
            )
            self._adj[target][source] = reverse_data
            self._pred[source][target] = reverse_data
        
        if is_new:
            self._num_edges += 1
        
        return self
    
    def remove_edge(self, source: NodeId, target: NodeId) -> AdjacencyListGraph:
        """Remove an edge from the graph."""
        if not self.has_edge(source, target):
            return self
        
        del self._adj[source][target]
        del self._pred[target][source]
        
        if not self._directed:
            if source in self._adj.get(target, {}):
                del self._adj[target][source]
                del self._pred[source][target]
        
        self._num_edges -= 1
        return self
    
    # =========================================================================
    # Neighbor Operations
    # =========================================================================
    
    def neighbors(self, node: NodeId) -> Iterator[NodeId]:
        return iter(self._adj.get(node, {}).keys())
    
    def predecessors(self, node: NodeId) -> Iterator[NodeId]:
        return iter(self._pred.get(node, {}).keys())
    
    def degree(self, node: NodeId) -> int:
        return len(self._adj.get(node, {}))
    
    def in_degree(self, node: NodeId) -> int:
        return len(self._pred.get(node, {}))
    
    # =========================================================================
    # Optimized Methods
    # =========================================================================
    
    def neighbor_list(self, node: NodeId) -> List[NodeId]:
        """Return neighbors as a list (faster for multiple iterations)."""
        return list(self._adj.get(node, {}).keys())
    
    def adjacency(self) -> Iterator[tuple[NodeId, Dict[NodeId, EdgeData]]]:
        """Iterate over (node, adjacency_dict) pairs."""
        for node in self._nodes:
            yield node, self._adj.get(node, {})
    
    def edges_from(self, node: NodeId) -> Iterator[EdgeData]:
        """Iterate over edge data for outgoing edges from a node."""
        for edge_data in self._adj.get(node, {}).values():
            yield edge_data
    
    def edges_to(self, node: NodeId) -> Iterator[EdgeData]:
        """Iterate over edge data for incoming edges to a node."""
        for edge_data in self._pred.get(node, {}).values():
            yield edge_data
    
    # =========================================================================
    # Bulk Operations
    # =========================================================================
    
    def add_nodes_from(
        self,
        nodes: List[NodeId],
        **default_attributes: Any,
    ) -> AdjacencyListGraph:
        """Add multiple nodes at once."""
        for node in nodes:
            self.add_node(node, **default_attributes)
        return self
    
    def add_edges_from(
        self,
        edges: List[tuple],
        weight: Weight = 1.0,
    ) -> AdjacencyListGraph:
        """
        Add multiple edges at once.
        
        Args:
            edges: List of (source, target) or (source, target, weight) tuples
            weight: Default weight if not specified per edge
        """
        for edge in edges:
            if len(edge) == 2:
                self.add_edge(edge[0], edge[1], weight=weight)
            elif len(edge) >= 3:
                self.add_edge(edge[0], edge[1], weight=edge[2])
        return self
    
    def clear(self) -> AdjacencyListGraph:
        """Remove all nodes and edges."""
        self._nodes.clear()
        self._adj.clear()
        self._pred.clear()
        self._num_edges = 0
        return self
    
    # =========================================================================
    # Conversion
    # =========================================================================
    
    def to_undirected(self) -> AdjacencyListGraph:
        """Return an undirected version of this graph."""
        if not self._directed:
            return self.copy()
        
        undirected = AdjacencyListGraph(directed=False)
        
        # Copy nodes
        for node, data in self._nodes.items():
            undirected.add_node(
                node,
                weight=data.weight,
                position=data.position,
                **data.attributes,
            )
        
        # Copy edges (will be made symmetric automatically)
        for source, target in self.edges():
            edge_data = self.get_edge_data(source, target)
            weight = edge_data.weight if edge_data else 1.0
            attrs = edge_data.attributes if edge_data else {}
            
            # Only add if not already added from reverse direction
            if not undirected.has_edge(source, target):
                undirected.add_edge(source, target, weight=weight, **attrs)
        
        return undirected
    
    def to_directed(self) -> AdjacencyListGraph:
        """Return a directed version of this graph."""
        if self._directed:
            return self.copy()
        
        directed = AdjacencyListGraph(directed=True)
        
        # Copy nodes
        for node, data in self._nodes.items():
            directed.add_node(
                node,
                weight=data.weight,
                position=data.position,
                **data.attributes,
            )
        
        # Copy edges (both directions explicitly)
        for source, target in self.edges():
            edge_data = self.get_edge_data(source, target)
            weight = edge_data.weight if edge_data else 1.0
            attrs = edge_data.attributes if edge_data else {}
            directed.add_edge(source, target, weight=weight, **attrs)
        
        return directed
