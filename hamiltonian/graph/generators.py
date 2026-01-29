"""
Graph generators for testing.

Has a bunch of common graph types you can generate with reproducible seeds.

TODO: add TSPLIB parser eventually
"""

from __future__ import annotations
import random
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from hamilton.graph.adjacency_list import AdjacencyListGraph
from hamilton.graph.geometric import GeometricGraph
from hamilton.graph.base import GraphBase


class GraphGenerator:
    """Factory for making various graph types."""
    
    @staticmethod
    def complete(n: int, directed: bool = False, weighted: bool = False, seed: Optional[int] = None) -> AdjacencyListGraph:
        """Make a complete graph K_n."""
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        for i in range(n):
            for j in range(i + 1, n):
                w = rng.uniform(1, 10) if weighted else 1.0
                g.add_edge(i, j, weight=w)
        return g
    
    @staticmethod
    def cycle(n: int, directed: bool = False) -> AdjacencyListGraph:
        """Make a cycle graph C_n."""
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        for i in range(n):
            g.add_edge(i, (i + 1) % n)
        return g
    
    @staticmethod
    def path(n: int, directed: bool = False) -> AdjacencyListGraph:
        """Make a path graph P_n."""
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        for i in range(n - 1):
            g.add_edge(i, i + 1)
        return g
    
    @staticmethod
    def grid(rows: int, cols: int, directed: bool = False, include_diagonals: bool = False) -> AdjacencyListGraph:
        """Make a 2D grid graph."""
        g = AdjacencyListGraph(directed=directed)
        for r in range(rows):
            for c in range(cols):
                g.add_node((r, c), position=(float(c), float(r)))
        
        for r in range(rows):
            for c in range(cols):
                if c + 1 < cols:
                    g.add_edge((r, c), (r, c + 1))
                if r + 1 < rows:
                    g.add_edge((r, c), (r + 1, c))
                if include_diagonals:
                    if r + 1 < rows and c + 1 < cols:
                        g.add_edge((r, c), (r + 1, c + 1))
                    if r + 1 < rows and c - 1 >= 0:
                        g.add_edge((r, c), (r + 1, c - 1))
        return g
    
    @staticmethod
    def erdos_renyi(n: int, p: float, directed: bool = False, seed: Optional[int] = None) -> AdjacencyListGraph:
        """
        Generate Erdos-Renyi random graph G(n, p).
        Each edge exists with probability p.
        """
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        for i in range(n):
            start = 0 if directed else i + 1
            for j in range(start, n):
                if i != j and rng.random() < p:
                    g.add_edge(i, j)
        return g
    
    @staticmethod
    def barabasi_albert(n: int, m: int, seed: Optional[int] = None) -> AdjacencyListGraph:
        """
        Generate Barabasi-Albert scale-free graph.
        New nodes connect to m existing nodes with preferential attachment.
        """
        if m < 1 or m >= n:
            raise ValueError("m must be at least 1 and less than n")
        
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=False)
        
        # start with complete graph of m+1 nodes
        for i in range(m + 1):
            g.add_node(i)
        for i in range(m + 1):
            for j in range(i + 1, m + 1):
                g.add_edge(i, j)
        
        # add remaining nodes with preferential attachment
        targets = list(range(m + 1)) * m  # degree list
        
        for i in range(m + 1, n):
            g.add_node(i)
            chosen = set()
            while len(chosen) < m:
                target = rng.choice(targets)
                if target not in chosen:
                    chosen.add(target)
                    g.add_edge(i, target)
                    targets.append(target)
                    targets.append(i)
        
        return g
    
    @staticmethod
    def watts_strogatz(n: int, k: int, p: float, seed: Optional[int] = None) -> AdjacencyListGraph:
        """
        Generate Watts-Strogatz small-world graph.
        Start with ring lattice, then rewire edges with prob p.
        """
        if k % 2 != 0:
            raise ValueError("k must be even")
        
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=False)
        
        # ring lattice
        for i in range(n):
            g.add_node(i)
        
        for i in range(n):
            for j in range(1, k // 2 + 1):
                g.add_edge(i, (i + j) % n)
        
        # rewire
        for i in range(n):
            for j in range(1, k // 2 + 1):
                if rng.random() < p:
                    target = (i + j) % n
                    g.remove_edge(i, target)
                    candidates = [x for x in range(n) if x != i and not g.has_edge(i, x)]
                    if candidates:
                        new_target = rng.choice(candidates)
                        g.add_edge(i, new_target)
        
        return g
    
    @staticmethod
    def geometric(n: int, radius: float, dimensions: int = 2, seed: Optional[int] = None) -> GeometricGraph:
        """Random geometric graph - connect nodes within radius."""
        return GeometricGraph.random_geometric(n, radius, dimensions=dimensions, seed=seed)
    
    @staticmethod
    def star(n: int, directed: bool = False) -> AdjacencyListGraph:
        """Star graph with center at node 0."""
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        for i in range(1, n):
            g.add_edge(0, i)
        return g
    
    @staticmethod
    def wheel(n: int, directed: bool = False) -> AdjacencyListGraph:
        """Wheel graph - hub connected to a cycle."""
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        # hub
        for i in range(1, n):
            g.add_edge(0, i)
        # rim
        for i in range(1, n - 1):
            g.add_edge(i, i + 1)
        g.add_edge(n - 1, 1)
        return g
    
    @staticmethod
    def bipartite(n1: int, n2: int, p: float = 1.0, seed: Optional[int] = None) -> AdjacencyListGraph:
        """Random bipartite graph."""
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=False)
        
        for i in range(n1):
            g.add_node(f"A{i}")
        for i in range(n2):
            g.add_node(f"B{i}")
        
        for i in range(n1):
            for j in range(n2):
                if rng.random() < p:
                    g.add_edge(f"A{i}", f"B{j}")
        
        return g
    
    @staticmethod
    def regular(n: int, degree: int, seed: Optional[int] = None) -> AdjacencyListGraph:
        """
        Random regular graph where all nodes have same degree.
        Uses configuration model with retries.
        """
        if n * degree % 2 != 0:
            raise ValueError("n * degree must be even")
        if degree >= n:
            raise ValueError("degree must be less than n")
        
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=False)
        for i in range(n):
            g.add_node(i)
        
        # configuration model - might need multiple tries
        max_attempts = 100
        for _ in range(max_attempts):
            g = AdjacencyListGraph(directed=False)
            for i in range(n):
                g.add_node(i)
            
            stubs = list(range(n)) * degree
            rng.shuffle(stubs)
            
            success = True
            while stubs:
                u = stubs.pop()
                v = stubs.pop()
                if u == v or g.has_edge(u, v):
                    success = False
                    break
                g.add_edge(u, v)
            
            if success:
                return g
        
        raise RuntimeError("couldn't generate regular graph after many attempts")
    
    @staticmethod
    def hamiltonian_guaranteed(n: int, extra_edges: int = 0, seed: Optional[int] = None) -> AdjacencyListGraph:
        """
        Generate a graph that definitely has a Hamiltonian cycle.
        Useful for testing - adds extra random edges too.
        """
        rng = random.Random(seed)
        nodes = list(range(n))
        rng.shuffle(nodes)
        
        g = AdjacencyListGraph(directed=False)
        for i in range(n):
            g.add_node(i)
        
        # create hamiltonian cycle
        for i in range(n):
            g.add_edge(nodes[i], nodes[(i + 1) % n])
        
        # add some extra edges
        added = 0
        attempts = 0
        while added < extra_edges and attempts < extra_edges * 10:
            u, v = rng.sample(range(n), 2)
            if not g.has_edge(u, v):
                g.add_edge(u, v)
                added += 1
            attempts += 1
        
        return g
    
    @classmethod
    def from_spec(cls, spec: str, **kwargs) -> GraphBase:
        """Generate graph from a spec string like 'erdos_renyi'."""
        generators = {
            "complete": cls.complete,
            "cycle": cls.cycle,
            "path": cls.path,
            "grid": cls.grid,
            "erdos_renyi": cls.erdos_renyi,
            "barabasi_albert": cls.barabasi_albert,
            "watts_strogatz": cls.watts_strogatz,
            "geometric": cls.geometric,
            "star": cls.star,
            "wheel": cls.wheel,
            "bipartite": cls.bipartite,
            "regular": cls.regular,
            "hamiltonian": cls.hamiltonian_guaranteed,
        }
        
        if spec not in generators:
            raise ValueError(f"Unknown generator: {spec}. Available: {list(generators.keys())}")
        
        return generators[spec](**kwargs)
