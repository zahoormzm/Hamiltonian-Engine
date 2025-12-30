"""
Graph generators for testing and benchmarking.

Provides deterministic and stochastic graph generation with reproducible seeds.

TODO: Add TSPLIB format parser (see http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/)
"""

from __future__ import annotations
import random
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from hamilton.graph.adjacency_list import AdjacencyListGraph
from hamilton.graph.geometric import GeometricGraph
from hamilton.graph.base import GraphBase


class GraphGenerator:
    """Factory for generating various graph types."""
    
    @staticmethod
    def complete(n: int, directed: bool = False, weighted: bool = False, seed: Optional[int] = None) -> AdjacencyListGraph:
        """Generate complete graph K_n."""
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
        """Generate cycle graph C_n."""
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        for i in range(n):
            g.add_edge(i, (i + 1) % n)
        return g
    
    @staticmethod
    def path(n: int, directed: bool = False) -> AdjacencyListGraph:
        """Generate path graph P_n."""
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        for i in range(n - 1):
            g.add_edge(i, i + 1)
        return g
    
    @staticmethod
    def grid(rows: int, cols: int, directed: bool = False, include_diagonals: bool = False) -> AdjacencyListGraph:
        """Generate 2D grid/lattice graph."""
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
        """Generate Erdős–Rényi random graph G(n, p)."""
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
        """Generate Barabási–Albert preferential attachment graph."""
        if m < 1 or m >= n:
            raise ValueError("m must be at least 1 and less than n")
        
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=False)
        
        # Start with complete graph of m+1 nodes
        for i in range(m + 1):
            g.add_node(i)
        for i in range(m + 1):
            for j in range(i + 1, m + 1):
                g.add_edge(i, j)
        
        # Add remaining nodes with preferential attachment
        targets = list(range(m + 1)) * m  # Degree list for preferential attachment
        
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
        """Generate Watts-Strogatz small-world graph."""
        if k % 2 != 0:
            raise ValueError("k must be even")
        
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=False)
        
        # Create ring lattice
        for i in range(n):
            g.add_node(i)
        
        for i in range(n):
            for j in range(1, k // 2 + 1):
                g.add_edge(i, (i + j) % n)
        
        # Rewire edges
        for i in range(n):
            for j in range(1, k // 2 + 1):
                if rng.random() < p:
                    target = (i + j) % n
                    g.remove_edge(i, target)
                    # Choose new target
                    candidates = [x for x in range(n) if x != i and not g.has_edge(i, x)]
                    if candidates:
                        new_target = rng.choice(candidates)
                        g.add_edge(i, new_target)
        
        return g
    
    @staticmethod
    def geometric(n: int, radius: float, dimensions: int = 2, seed: Optional[int] = None) -> GeometricGraph:
        """Generate random geometric graph."""
        return GeometricGraph.random_geometric(n, radius, dimensions=dimensions, seed=seed)
    
    @staticmethod
    def star(n: int, directed: bool = False) -> AdjacencyListGraph:
        """Generate star graph with center node 0."""
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        for i in range(1, n):
            g.add_edge(0, i)
        return g
    
    @staticmethod
    def wheel(n: int, directed: bool = False) -> AdjacencyListGraph:
        """Generate wheel graph (hub + cycle)."""
        g = AdjacencyListGraph(directed=directed)
        for i in range(n):
            g.add_node(i)
        # Hub connections
        for i in range(1, n):
            g.add_edge(0, i)
        # Rim connections
        for i in range(1, n - 1):
            g.add_edge(i, i + 1)
        g.add_edge(n - 1, 1)
        return g
    
    @staticmethod
    def bipartite(n1: int, n2: int, p: float = 1.0, seed: Optional[int] = None) -> AdjacencyListGraph:
        """Generate random bipartite graph."""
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
        """Generate random regular graph (all nodes have same degree)."""
        if n * degree % 2 != 0:
            raise ValueError("n * degree must be even")
        if degree >= n:
            raise ValueError("degree must be less than n")
        
        rng = random.Random(seed)
        g = AdjacencyListGraph(directed=False)
        for i in range(n):
            g.add_node(i)
        
        # Configuration model with retry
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
        
        raise RuntimeError("Could not generate regular graph")
    
    @staticmethod
    def hamiltonian_guaranteed(n: int, extra_edges: int = 0, seed: Optional[int] = None) -> AdjacencyListGraph:
        """Generate graph with guaranteed Hamiltonian cycle plus extra edges."""
        rng = random.Random(seed)
        nodes = list(range(n))
        rng.shuffle(nodes)
        
        g = AdjacencyListGraph(directed=False)
        for i in range(n):
            g.add_node(i)
        
        # Create Hamiltonian cycle
        for i in range(n):
            g.add_edge(nodes[i], nodes[(i + 1) % n])
        
        # Add extra random edges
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
        """Generate graph from specification string."""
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
