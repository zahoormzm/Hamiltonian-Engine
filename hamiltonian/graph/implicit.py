"""
Implicit graph representation for procedurally generated graphs.

Edges/neighbors are computed on-the-fly, enabling graphs too large to materialize.
"""

from __future__ import annotations
from typing import Any, Callable, Dict, Iterator, List, Optional, Set
from hamilton.core.types import EdgeData, EdgeId, GraphType, NodeData, NodeId, Position, Weight
from hamilton.graph.base import GraphBase


class ImplicitGraph(GraphBase):
    """
    Graph where structure is defined by functions rather than stored data.
    
    Useful for:
    - State-space search (nodes = states, edges = transitions)
    - Huge graphs that can't fit in memory
    - Procedurally generated graphs
    """
    
    def __init__(
        self,
        nodes_fn: Callable[[], Iterator[NodeId]],
        neighbors_fn: Callable[[NodeId], Iterator[NodeId]],
        edge_weight_fn: Optional[Callable[[NodeId, NodeId], Weight]] = None,
        node_count: Optional[int] = None,
        directed: bool = True,
    ):
        self._nodes_fn = nodes_fn
        self._neighbors_fn = neighbors_fn
        self._edge_weight_fn = edge_weight_fn or (lambda s, t: 1.0)
        self._node_count = node_count
        self._directed = directed
        self._cached_nodes: Optional[Set[NodeId]] = None
    
    @property
    def graph_type(self) -> GraphType:
        return GraphType.IMPLICIT
    
    @property
    def is_directed(self) -> bool:
        return self._directed
    
    @property
    def is_weighted(self) -> bool:
        return self._edge_weight_fn is not None
    
    @property
    def num_nodes(self) -> int:
        if self._node_count is not None:
            return self._node_count
        if self._cached_nodes is not None:
            return len(self._cached_nodes)
        self._cached_nodes = set(self._nodes_fn())
        return len(self._cached_nodes)
    
    @property
    def num_edges(self) -> int:
        count = 0
        for node in self.nodes():
            count += sum(1 for _ in self.neighbors(node))
        return count if self._directed else count // 2
    
    def nodes(self) -> Iterator[NodeId]:
        if self._cached_nodes is not None:
            return iter(self._cached_nodes)
        return self._nodes_fn()
    
    def has_node(self, node: NodeId) -> bool:
        if self._cached_nodes is not None:
            return node in self._cached_nodes
        return any(n == node for n in self._nodes_fn())
    
    def get_node_data(self, node: NodeId) -> Optional[NodeData]:
        if self.has_node(node):
            return NodeData(id=node)
        return None
    
    def add_node(self, node: NodeId, weight: Weight = 1.0, position: Optional[Position] = None, **attrs: Any) -> ImplicitGraph:
        raise NotImplementedError("ImplicitGraph does not support dynamic node addition")
    
    def remove_node(self, node: NodeId) -> ImplicitGraph:
        raise NotImplementedError("ImplicitGraph does not support node removal")
    
    def edges(self) -> Iterator[EdgeId]:
        seen: Set[EdgeId] = set()
        for source in self.nodes():
            for target in self.neighbors(source):
                edge = (source, target)
                if not self._directed:
                    edge = tuple(sorted(edge))
                if edge not in seen:
                    seen.add(edge)
                    yield (source, target)
    
    def has_edge(self, source: NodeId, target: NodeId) -> bool:
        return any(n == target for n in self.neighbors(source))
    
    def get_edge_data(self, source: NodeId, target: NodeId) -> Optional[EdgeData]:
        if not self.has_edge(source, target):
            return None
        return EdgeData(source=source, target=target, weight=self.get_edge_weight(source, target))
    
    def get_edge_weight(self, source: NodeId, target: NodeId) -> Weight:
        return self._edge_weight_fn(source, target)
    
    def add_edge(self, source: NodeId, target: NodeId, weight: Weight = 1.0, **attrs: Any) -> ImplicitGraph:
        raise NotImplementedError("ImplicitGraph does not support dynamic edge addition")
    
    def remove_edge(self, source: NodeId, target: NodeId) -> ImplicitGraph:
        raise NotImplementedError("ImplicitGraph does not support edge removal")
    
    def neighbors(self, node: NodeId) -> Iterator[NodeId]:
        return self._neighbors_fn(node)
    
    def predecessors(self, node: NodeId) -> Iterator[NodeId]:
        if not self._directed:
            return self.neighbors(node)
        for n in self.nodes():
            if any(neighbor == node for neighbor in self.neighbors(n)):
                yield n
    
    def degree(self, node: NodeId) -> int:
        return sum(1 for _ in self.neighbors(node))
    
    def in_degree(self, node: NodeId) -> int:
        return sum(1 for _ in self.predecessors(node))
    
    @classmethod
    def grid(cls, rows: int, cols: int, include_diagonals: bool = False) -> ImplicitGraph:
        """Create an implicit grid graph."""
        def nodes_fn():
            for r in range(rows):
                for c in range(cols):
                    yield (r, c)
        
        def neighbors_fn(node):
            r, c = node
            dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if include_diagonals:
                dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    yield (nr, nc)
        
        return cls(nodes_fn, neighbors_fn, node_count=rows * cols, directed=False)
    
    @classmethod
    def state_space(cls, initial_state: NodeId, transitions_fn: Callable[[NodeId], Iterator[NodeId]],
                   max_depth: Optional[int] = None) -> ImplicitGraph:
        """Create implicit graph from state space exploration."""
        discovered: Set[NodeId] = set()
        
        def explore(state, depth=0):
            if state in discovered:
                return
            if max_depth is not None and depth > max_depth:
                return
            discovered.add(state)
            for next_state in transitions_fn(state):
                explore(next_state, depth + 1)
        
        explore(initial_state)
        return cls(lambda: iter(discovered), transitions_fn, node_count=len(discovered))
