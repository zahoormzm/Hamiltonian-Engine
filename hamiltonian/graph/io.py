"""
Graph I/O for importing and exporting graphs in various formats.
"""

from __future__ import annotations
import json
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

from hamilton.graph.base import GraphBase
from hamilton.graph.adjacency_list import AdjacencyListGraph


class GraphIO:
    """Import/export graphs from various file formats."""
    
    @staticmethod
    def from_edge_list(edges: List[tuple], directed: bool = False, weighted: bool = False) -> AdjacencyListGraph:
        """Create graph from list of edges."""
        g = AdjacencyListGraph(directed=directed)
        for edge in edges:
            if len(edge) == 2:
                g.add_edge(edge[0], edge[1])
            elif len(edge) >= 3:
                g.add_edge(edge[0], edge[1], weight=edge[2])
        return g
    
    @staticmethod
    def to_edge_list(graph: GraphBase, weighted: bool = True) -> List[tuple]:
        """Export graph as edge list."""
        edges = []
        for s, t in graph.edges():
            if weighted:
                edges.append((s, t, graph.get_edge_weight(s, t)))
            else:
                edges.append((s, t))
        return edges
    
    @staticmethod
    def from_adjacency_dict(adj: Dict[Any, List[Any]], directed: bool = False) -> AdjacencyListGraph:
        """Create graph from adjacency dictionary."""
        g = AdjacencyListGraph(directed=directed)
        for node, neighbors in adj.items():
            g.add_node(node)
            for neighbor in neighbors:
                if isinstance(neighbor, tuple):
                    g.add_edge(node, neighbor[0], weight=neighbor[1])
                else:
                    g.add_edge(node, neighbor)
        return g
    
    @staticmethod
    def to_adjacency_dict(graph: GraphBase) -> Dict[Any, List[Any]]:
        """Export graph as adjacency dictionary."""
        return {node: list(graph.neighbors(node)) for node in graph.nodes()}
    
    @staticmethod
    def from_json_file(path: Union[str, Path], graph_class: Type[GraphBase] = AdjacencyListGraph) -> GraphBase:
        """Load graph from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return graph_class.from_dict(data)
    
    @staticmethod
    def to_json_file(graph: GraphBase, path: Union[str, Path], indent: int = 2) -> None:
        """Save graph to JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(graph.to_dict(), f, indent=indent)
    
    @staticmethod
    def from_csv_file(path: Union[str, Path], directed: bool = False, has_header: bool = True,
                     source_col: int = 0, target_col: int = 1, weight_col: Optional[int] = None) -> AdjacencyListGraph:
        """Load graph from CSV edge list file."""
        g = AdjacencyListGraph(directed=directed)
        with open(path, 'r') as f:
            reader = csv.reader(f)
            if has_header:
                next(reader)
            for row in reader:
                source, target = row[source_col], row[target_col]
                try:
                    source, target = int(source), int(target)
                except ValueError:
                    pass
                weight = float(row[weight_col]) if weight_col is not None else 1.0
                g.add_edge(source, target, weight=weight)
        return g
    
    @staticmethod
    def to_csv_file(graph: GraphBase, path: Union[str, Path], include_weights: bool = True) -> None:
        """Save graph to CSV edge list file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ['source', 'target'] + (['weight'] if include_weights else [])
            writer.writerow(header)
            for s, t in graph.edges():
                row = [s, t] + ([graph.get_edge_weight(s, t)] if include_weights else [])
                writer.writerow(row)
    
    @staticmethod
    def from_networkx(nx_graph: Any) -> AdjacencyListGraph:
        """Import from NetworkX graph."""
        g = AdjacencyListGraph(directed=nx_graph.is_directed())
        for node, data in nx_graph.nodes(data=True):
            g.add_node(node, **data)
        for u, v, data in nx_graph.edges(data=True):
            weight = data.get('weight', 1.0)
            g.add_edge(u, v, weight=weight, **{k: v for k, v in data.items() if k != 'weight'})
        return g
    
    @staticmethod
    def to_networkx(graph: GraphBase) -> Any:
        """Export to NetworkX graph."""
        import networkx as nx
        G = nx.DiGraph() if graph.is_directed else nx.Graph()
        for node in graph.nodes():
            data = graph.get_node_data(node)
            attrs = data.attributes if data else {}
            G.add_node(node, **attrs)
        for s, t in graph.edges():
            G.add_edge(s, t, weight=graph.get_edge_weight(s, t))
        return G
    
    @staticmethod
    def from_dot_file(path: Union[str, Path]) -> AdjacencyListGraph:
        """Load graph from DOT file (basic support)."""
        g = AdjacencyListGraph(directed=True)
        with open(path, 'r') as f:
            content = f.read()
        
        import re
        # Simple edge pattern
        edge_pattern = r'(\w+)\s*[-=]>\s*(\w+)'
        for match in re.finditer(edge_pattern, content):
            g.add_edge(match.group(1), match.group(2))
        
        return g
    
    @staticmethod
    def to_dot(graph: GraphBase, name: str = "G") -> str:
        """Export graph to DOT format string."""
        lines = [f"{'digraph' if graph.is_directed else 'graph'} {name} {{"]
        edge_sym = "->" if graph.is_directed else "--"
        for s, t in graph.edges():
            w = graph.get_edge_weight(s, t)
            if w != 1.0:
                lines.append(f'  {s} {edge_sym} {t} [weight={w}];')
            else:
                lines.append(f'  {s} {edge_sym} {t};')
        lines.append("}")
        return "\n".join(lines)
