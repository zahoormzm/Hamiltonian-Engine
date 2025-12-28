"""
Adjacency matrix graph representation.

Optimized for dense graphs with O(1) edge lookup.
"""

from __future__ import annotations
from typing import Any, Dict, Iterator, List, Optional
import numpy as np

from hamilton.core.types import EdgeData, EdgeId, GraphType, NodeData, NodeId, Position, Weight
from hamilton.graph.base import GraphBase


class AdjacencyMatrixGraph(GraphBase):
    """Graph using NumPy adjacency matrix. O(V²) space, O(1) edge lookup."""
    
    def __init__(self, directed: bool = False, num_nodes: int = 0, dtype: np.dtype = np.float64):
        self._directed = directed
        self._dtype = dtype
        self._node_to_idx: Dict[NodeId, int] = {}
        self._idx_to_node: Dict[int, NodeId] = {}
        self._node_data: Dict[NodeId, NodeData] = {}
        self._next_idx = 0
        self._matrix: np.ndarray = np.zeros((max(num_nodes, 16), max(num_nodes, 16)), dtype=dtype)
        self._edge_attrs: Dict[EdgeId, Dict[str, Any]] = {}
    
    @property
    def graph_type(self) -> GraphType:
        return GraphType.ADJACENCY_MATRIX
    
    @property
    def is_directed(self) -> bool:
        return self._directed
    
    @property
    def is_weighted(self) -> bool:
        vals = np.unique(self._matrix[self._matrix != 0])
        return len(vals) > 1 or (len(vals) == 1 and vals[0] != 1.0)
    
    @property
    def num_nodes(self) -> int:
        return len(self._node_to_idx)
    
    @property
    def num_edges(self) -> int:
        n = np.count_nonzero(self._matrix[:self._next_idx, :self._next_idx])
        return n // 2 if not self._directed else n
    
    @property
    def matrix(self) -> np.ndarray:
        n = self._next_idx
        return self._matrix[:n, :n]
    
    def _ensure_capacity(self, min_nodes: int) -> None:
        if min_nodes > self._matrix.shape[0]:
            new_size = max(min_nodes, self._matrix.shape[0] * 2)
            new_matrix = np.zeros((new_size, new_size), dtype=self._dtype)
            new_matrix[:self._matrix.shape[0], :self._matrix.shape[0]] = self._matrix
            self._matrix = new_matrix
    
    def _get_or_create_idx(self, node: NodeId) -> int:
        if node in self._node_to_idx:
            return self._node_to_idx[node]
        idx = self._next_idx
        self._ensure_capacity(idx + 1)
        self._node_to_idx[node] = idx
        self._idx_to_node[idx] = node
        self._next_idx += 1
        return idx
    
    def nodes(self) -> Iterator[NodeId]:
        return iter(self._node_to_idx.keys())
    
    def has_node(self, node: NodeId) -> bool:
        return node in self._node_to_idx
    
    def get_node_data(self, node: NodeId) -> Optional[NodeData]:
        return self._node_data.get(node)
    
    def add_node(self, node: NodeId, weight: Weight = 1.0, position: Optional[Position] = None, **attrs: Any) -> AdjacencyMatrixGraph:
        self._get_or_create_idx(node)
        self._node_data[node] = NodeData(id=node, weight=weight, position=position, attributes=attrs)
        return self
    
    def remove_node(self, node: NodeId) -> AdjacencyMatrixGraph:
        if node not in self._node_to_idx:
            return self
        idx = self._node_to_idx[node]
        self._matrix[idx, :] = 0
        self._matrix[:, idx] = 0
        del self._node_to_idx[node]
        del self._idx_to_node[idx]
        self._node_data.pop(node, None)
        return self
    
    def edges(self) -> Iterator[EdgeId]:
        for i in range(self._next_idx):
            if i not in self._idx_to_node:
                continue
            for j in range(0 if self._directed else i + 1, self._next_idx):
                if j in self._idx_to_node and self._matrix[i, j] != 0:
                    yield (self._idx_to_node[i], self._idx_to_node[j])
    
    def has_edge(self, source: NodeId, target: NodeId) -> bool:
        if source not in self._node_to_idx or target not in self._node_to_idx:
            return False
        return self._matrix[self._node_to_idx[source], self._node_to_idx[target]] != 0
    
    def get_edge_data(self, source: NodeId, target: NodeId) -> Optional[EdgeData]:
        if not self.has_edge(source, target):
            return None
        return EdgeData(source=source, target=target, weight=self.get_edge_weight(source, target),
                       attributes=self._edge_attrs.get((source, target), {}))
    
    def get_edge_weight(self, source: NodeId, target: NodeId) -> Weight:
        if source not in self._node_to_idx or target not in self._node_to_idx:
            return 0.0
        return float(self._matrix[self._node_to_idx[source], self._node_to_idx[target]])
    
    def add_edge(self, source: NodeId, target: NodeId, weight: Weight = 1.0, **attrs: Any) -> AdjacencyMatrixGraph:
        i, j = self._get_or_create_idx(source), self._get_or_create_idx(target)
        if source not in self._node_data:
            self._node_data[source] = NodeData(id=source)
        if target not in self._node_data:
            self._node_data[target] = NodeData(id=target)
        self._matrix[i, j] = weight
        if not self._directed:
            self._matrix[j, i] = weight
        if attrs:
            self._edge_attrs[(source, target)] = attrs
        return self
    
    def remove_edge(self, source: NodeId, target: NodeId) -> AdjacencyMatrixGraph:
        if not self.has_edge(source, target):
            return self
        i, j = self._node_to_idx[source], self._node_to_idx[target]
        self._matrix[i, j] = 0
        if not self._directed:
            self._matrix[j, i] = 0
        return self
    
    def neighbors(self, node: NodeId) -> Iterator[NodeId]:
        if node not in self._node_to_idx:
            return
        i = self._node_to_idx[node]
        for j in range(self._next_idx):
            if j in self._idx_to_node and self._matrix[i, j] != 0:
                yield self._idx_to_node[j]
    
    def predecessors(self, node: NodeId) -> Iterator[NodeId]:
        if node not in self._node_to_idx:
            return
        j = self._node_to_idx[node]
        for i in range(self._next_idx):
            if i in self._idx_to_node and self._matrix[i, j] != 0:
                yield self._idx_to_node[i]
    
    def degree(self, node: NodeId) -> int:
        if node not in self._node_to_idx:
            return 0
        return int(np.count_nonzero(self._matrix[self._node_to_idx[node], :]))
    
    def in_degree(self, node: NodeId) -> int:
        if node not in self._node_to_idx:
            return 0
        return int(np.count_nonzero(self._matrix[:, self._node_to_idx[node]]))
    
    def degree_matrix(self) -> np.ndarray:
        return np.diag(np.count_nonzero(self.matrix, axis=1).astype(self._dtype))
    
    def laplacian_matrix(self) -> np.ndarray:
        return self.degree_matrix() - self.matrix
    
    @classmethod
    def from_numpy(cls, matrix: np.ndarray, directed: bool = False, node_ids: Optional[List[NodeId]] = None) -> AdjacencyMatrixGraph:
        n = matrix.shape[0]
        node_ids = node_ids or list(range(n))
        graph = cls(directed=directed, num_nodes=n, dtype=matrix.dtype)
        for i, node in enumerate(node_ids):
            graph.add_node(node)
        for i in range(n):
            for j in range(n):
                if matrix[i, j] != 0:
                    graph.add_edge(node_ids[i], node_ids[j], weight=float(matrix[i, j]))
        return graph
    
    def to_numpy(self) -> np.ndarray:
        return self.matrix.copy()
