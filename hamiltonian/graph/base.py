"""
Abstract graph interface for the Hamilton engine.

This module defines the Graph protocol and base class that all graph
representations must implement, ensuring consistent behavior across
adjacency list, matrix, geometric, and implicit representations.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

from hamilton.core.types import (
    EdgeData,
    EdgeId,
    GraphType,
    NodeData,
    NodeId,
    Position,
    Weight,
)


class GraphBase(ABC):
    """
    Abstract base class for all graph representations.
    
    This class defines the interface that all graph implementations must
    provide, enabling solver and problem code to work with any representation.
    
    Design principles:
    - Immutable operations return new graphs
    - Mutable operations modify in place and return self
    - All graphs are directed (undirected = symmetric edges)
    - Supports weighted nodes and edges
    - Hashable for experiment reproducibility
    """
    
    # =========================================================================
    # Abstract Properties
    # =========================================================================
    
    @property
    @abstractmethod
    def graph_type(self) -> GraphType:
        """Return the type of this graph representation."""
        pass
    
    @property
    @abstractmethod
    def is_directed(self) -> bool:
        """Whether the graph is directed."""
        pass
    
    @property
    @abstractmethod
    def is_weighted(self) -> bool:
        """Whether edges have weights."""
        pass
    
    @property
    @abstractmethod
    def num_nodes(self) -> int:
        """Number of nodes in the graph."""
        pass
    
    @property
    @abstractmethod
    def num_edges(self) -> int:
        """Number of edges in the graph."""
        pass
    
    # =========================================================================
    # Abstract Node Operations
    # =========================================================================
    
    @abstractmethod
    def nodes(self) -> Iterator[NodeId]:
        """Iterate over all node IDs."""
        pass
    
    @abstractmethod
    def has_node(self, node: NodeId) -> bool:
        """Check if a node exists in the graph."""
        pass
    
    @abstractmethod
    def get_node_data(self, node: NodeId) -> Optional[NodeData]:
        """Get data associated with a node."""
        pass
    
    @abstractmethod
    def add_node(
        self,
        node: NodeId,
        weight: Weight = 1.0,
        position: Optional[Position] = None,
        **attributes: Any,
    ) -> GraphBase:
        """Add a node to the graph."""
        pass
    
    @abstractmethod
    def remove_node(self, node: NodeId) -> GraphBase:
        """Remove a node and all incident edges."""
        pass
    
    # =========================================================================
    # Abstract Edge Operations
    # =========================================================================
    
    @abstractmethod
    def edges(self) -> Iterator[EdgeId]:
        """Iterate over all edges as (source, target) tuples."""
        pass
    
    @abstractmethod
    def has_edge(self, source: NodeId, target: NodeId) -> bool:
        """Check if an edge exists."""
        pass
    
    @abstractmethod
    def get_edge_data(self, source: NodeId, target: NodeId) -> Optional[EdgeData]:
        """Get data associated with an edge."""
        pass
    
    @abstractmethod
    def get_edge_weight(self, source: NodeId, target: NodeId) -> Weight:
        """Get the weight of an edge (default 1.0 if unweighted)."""
        pass
    
    @abstractmethod
    def add_edge(
        self,
        source: NodeId,
        target: NodeId,
        weight: Weight = 1.0,
        **attributes: Any,
    ) -> GraphBase:
        """Add an edge to the graph."""
        pass
    
    @abstractmethod
    def remove_edge(self, source: NodeId, target: NodeId) -> GraphBase:
        """Remove an edge from the graph."""
        pass
    
    # =========================================================================
    # Abstract Neighbor Operations
    # =========================================================================
    
    @abstractmethod
    def neighbors(self, node: NodeId) -> Iterator[NodeId]:
        """Iterate over neighbors of a node (outgoing edges for directed)."""
        pass
    
    @abstractmethod
    def predecessors(self, node: NodeId) -> Iterator[NodeId]:
        """Iterate over predecessors of a node (incoming edges for directed)."""
        pass
    
    @abstractmethod
    def degree(self, node: NodeId) -> int:
        """Get the degree of a node (out-degree for directed)."""
        pass
    
    @abstractmethod
    def in_degree(self, node: NodeId) -> int:
        """Get the in-degree of a node."""
        pass
    
    # =========================================================================
    # Concrete Methods (with default implementations)
    # =========================================================================
    
    def node_list(self) -> List[NodeId]:
        """Return a list of all node IDs."""
        return list(self.nodes())
    
    def edge_list(self) -> List[EdgeId]:
        """Return a list of all edges."""
        return list(self.edges())
    
    def is_empty(self) -> bool:
        """Check if the graph has no nodes."""
        return self.num_nodes == 0
    
    def density(self) -> float:
        """
        Calculate the graph density.
        
        For directed graphs: |E| / (|V| * (|V| - 1))
        For undirected: 2 * |E| / (|V| * (|V| - 1))
        """
        n = self.num_nodes
        if n <= 1:
            return 0.0
        max_edges = n * (n - 1) if self.is_directed else n * (n - 1) // 2
        return self.num_edges / max_edges
    
    def out_degree(self, node: NodeId) -> int:
        """Get the out-degree of a node (alias for degree)."""
        return self.degree(node)
    
    def total_weight(self) -> Weight:
        """Sum of all edge weights."""
        return sum(self.get_edge_weight(s, t) for s, t in self.edges())
    
    def neighbor_weights(self, node: NodeId) -> Iterator[Tuple[NodeId, Weight]]:
        """Iterate over (neighbor, edge_weight) pairs."""
        for neighbor in self.neighbors(node):
            yield neighbor, self.get_edge_weight(node, neighbor)
    
    # =========================================================================
    # Graph Analysis
    # =========================================================================
    
    def is_connected(self) -> bool:
        """
        Check if the graph is connected.
        
        For directed graphs, checks weak connectivity.
        """
        if self.num_nodes <= 1:
            return True
        
        visited: Set[NodeId] = set()
        start = next(self.nodes())
        stack = [start]
        
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            
            # For weak connectivity, consider both directions
            for neighbor in self.neighbors(node):
                if neighbor not in visited:
                    stack.append(neighbor)
            if self.is_directed:
                for pred in self.predecessors(node):
                    if pred not in visited:
                        stack.append(pred)
        
        return len(visited) == self.num_nodes
    
    def connected_components(self) -> List[Set[NodeId]]:
        """Return the connected components of the graph."""
        visited: Set[NodeId] = set()
        components: List[Set[NodeId]] = []
        
        for start in self.nodes():
            if start in visited:
                continue
            
            component: Set[NodeId] = set()
            stack = [start]
            
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                component.add(node)
                
                for neighbor in self.neighbors(node):
                    if neighbor not in visited:
                        stack.append(neighbor)
                if self.is_directed:
                    for pred in self.predecessors(node):
                        if pred not in visited:
                            stack.append(pred)
            
            components.append(component)
        
        return components
    
    def largest_component(self) -> Set[NodeId]:
        """Return the largest connected component."""
        components = self.connected_components()
        return max(components, key=len, default=set())
    
    # =========================================================================
    # Subgraph Operations
    # =========================================================================
    
    def subgraph(self, nodes: Iterable[NodeId]) -> GraphBase:
        """
        Return a subgraph induced by the given nodes.
        
        Default implementation creates a new graph of the same type.
        Override for more efficient implementations.
        """
        node_set = set(nodes)
        
        # Create new empty graph of same type
        sub = self.__class__(directed=self.is_directed)
        
        # Add nodes
        for node in node_set:
            if self.has_node(node):
                data = self.get_node_data(node)
                if data:
                    sub.add_node(
                        node,
                        weight=data.weight,
                        position=data.position,
                        **data.attributes,
                    )
                else:
                    sub.add_node(node)
        
        # Add edges between nodes in the subgraph
        for source in node_set:
            if not self.has_node(source):
                continue
            for target in self.neighbors(source):
                if target in node_set:
                    data = self.get_edge_data(source, target)
                    weight = data.weight if data else 1.0
                    attrs = data.attributes if data else {}
                    sub.add_edge(source, target, weight=weight, **attrs)
        
        return sub
    
    def complement(self) -> GraphBase:
        """Return the complement graph (edges where there are none, vice versa)."""
        comp = self.__class__(directed=self.is_directed)
        
        # Add all nodes
        for node in self.nodes():
            data = self.get_node_data(node)
            if data:
                comp.add_node(
                    node,
                    weight=data.weight,
                    position=data.position,
                    **data.attributes,
                )
            else:
                comp.add_node(node)
        
        # Add edges that don't exist in original
        nodes = self.node_list()
        for i, source in enumerate(nodes):
            start = i + 1 if not self.is_directed else 0
            for j in range(start, len(nodes)):
                target = nodes[j]
                if source != target and not self.has_edge(source, target):
                    comp.add_edge(source, target)
        
        return comp
    
    # =========================================================================
    # Serialization
    # =========================================================================
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert graph to a serializable dictionary.
        
        Returns:
            Dictionary with 'nodes', 'edges', and 'metadata' keys
        """
        nodes = []
        for node in self.nodes():
            data = self.get_node_data(node)
            node_dict: Dict[str, Any] = {"id": node}
            if data:
                node_dict["weight"] = data.weight
                if data.position:
                    node_dict["position"] = data.position
                if data.attributes:
                    node_dict["attributes"] = data.attributes
            nodes.append(node_dict)
        
        edges = []
        for source, target in self.edges():
            data = self.get_edge_data(source, target)
            edge_dict: Dict[str, Any] = {"source": source, "target": target}
            if data:
                edge_dict["weight"] = data.weight
                if data.attributes:
                    edge_dict["attributes"] = data.attributes
            edges.append(edge_dict)
        
        return {
            "nodes": nodes,
            "edges": edges,
            "metadata": {
                "graph_type": self.graph_type.name,
                "directed": self.is_directed,
                "weighted": self.is_weighted,
            },
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> GraphBase:
        """Create a graph from a dictionary."""
        metadata = data.get("metadata", {})
        directed = metadata.get("directed", False)
        
        graph = cls(directed=directed)
        
        for node_dict in data.get("nodes", []):
            graph.add_node(
                node_dict["id"],
                weight=node_dict.get("weight", 1.0),
                position=tuple(node_dict["position"]) if node_dict.get("position") else None,
                **node_dict.get("attributes", {}),
            )
        
        for edge_dict in data.get("edges", []):
            graph.add_edge(
                edge_dict["source"],
                edge_dict["target"],
                weight=edge_dict.get("weight", 1.0),
                **edge_dict.get("attributes", {}),
            )
        
        return graph
    
    def to_json(self, **kwargs: Any) -> str:
        """Serialize graph to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)
    
    @classmethod
    def from_json(cls, json_str: str) -> GraphBase:
        """Create graph from JSON string."""
        return cls.from_dict(json.loads(json_str))
    
    # =========================================================================
    # Hashing for Reproducibility
    # =========================================================================
    
    def content_hash(self) -> str:
        """
        Compute a deterministic hash of the graph structure.
        
        This enables reproducibility checking in experiments.
        The hash is independent of iteration order.
        """
        # Sort nodes and edges for deterministic ordering
        nodes = sorted(
            (
                node,
                self.get_node_data(node).weight if self.get_node_data(node) else 1.0,
            )
            for node in self.nodes()
        )
        
        edges = sorted(
            (
                source,
                target,
                self.get_edge_weight(source, target),
            )
            for source, target in self.edges()
        )
        
        data = json.dumps({
            "nodes": nodes,
            "edges": edges,
            "directed": self.is_directed,
        }, sort_keys=True)
        
        return hashlib.sha256(data.encode()).hexdigest()
    
    def __hash__(self) -> int:
        """Hash based on content for set/dict usage."""
        return hash(self.content_hash())
    
    # =========================================================================
    # String Representations
    # =========================================================================
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"nodes={self.num_nodes}, "
            f"edges={self.num_edges}, "
            f"directed={self.is_directed})"
        )
    
    def __str__(self) -> str:
        return repr(self)
    
    def summary(self) -> str:
        """Return a detailed summary of the graph."""
        lines = [
            f"Graph: {self.__class__.__name__}",
            f"  Type: {self.graph_type.name}",
            f"  Nodes: {self.num_nodes}",
            f"  Edges: {self.num_edges}",
            f"  Directed: {self.is_directed}",
            f"  Weighted: {self.is_weighted}",
            f"  Density: {self.density():.4f}",
            f"  Connected: {self.is_connected()}",
            f"  Hash: {self.content_hash()[:16]}...",
        ]
        return "\n".join(lines)
    
    # =========================================================================
    # Iteration Support
    # =========================================================================
    
    def __len__(self) -> int:
        """Return number of nodes."""
        return self.num_nodes
    
    def __iter__(self) -> Iterator[NodeId]:
        """Iterate over nodes."""
        return self.nodes()
    
    def __contains__(self, item: Union[NodeId, EdgeId]) -> bool:
        """Check if node or edge exists."""
        if isinstance(item, tuple) and len(item) == 2:
            return self.has_edge(item[0], item[1])
        return self.has_node(item)
    
    # =========================================================================
    # Copy
    # =========================================================================
    
    def copy(self) -> GraphBase:
        """Create a deep copy of the graph."""
        return self.__class__.from_dict(self.to_dict())


# Type alias for the abstract base
Graph = GraphBase
