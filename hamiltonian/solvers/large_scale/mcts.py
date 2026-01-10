"""
Monte Carlo Tree Search solver for path problems.

Rollout-guided exploration balancing exploration and exploitation.

Known issue: Memory usage grows quickly for large graphs due to tree expansion.
TODO: Implement tree pruning for large search spaces
TODO: RAVE heuristic for faster value estimation
"""

from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@dataclass
class MCTSNode:
    """Node in MCTS tree."""
    state: List[NodeId]
    visited_nodes: Set[NodeId]
    parent: Optional["MCTSNode"] = None
    children: Dict[NodeId, "MCTSNode"] = field(default_factory=dict)
    visits: int = 0
    total_reward: float = 0.0
    untried_actions: Optional[List[NodeId]] = None
    
    @property
    def is_fully_expanded(self) -> bool:
        return self.untried_actions is not None and len(self.untried_actions) == 0
    
    def ucb1(self, exploration: float = 1.414) -> float:
        if self.visits == 0:
            return float('inf')
        exploitation = self.total_reward / self.visits
        exploration_term = exploration * math.sqrt(math.log(self.parent.visits) / self.visits) if self.parent else 0
        return exploitation + exploration_term


@register_solver("mcts")
class MCTSSolver(Solver):
    """
    Monte Carlo Tree Search for path problems.
    
    Features:
    - UCB1 selection
    - Random rollouts
    - Adaptive exploration
    
    Suitable for n ≤ 1000 (tree memory intensive)
    """
    
    @property
    def name(self) -> str:
        return "Monte Carlo Tree Search"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("exploration", float, 1.414, min_value=0.0, max_value=5.0),
            ParameterSpec("rollout_depth", int, 50, min_value=1, max_value=1000),
            ParameterSpec("max_tree_size", int, 10000, min_value=100),
        ]
    
    def _get_actions(self, node: MCTSNode, graph, all_nodes: Set[NodeId]) -> List[NodeId]:
        """Get available actions (unvisited neighbors)."""
        if not node.state:
            return list(all_nodes)
        
        current = node.state[-1]
        neighbors = [n for n in graph.neighbors(current) if n not in node.visited_nodes]
        
        if not neighbors:
            # Allow any unvisited node if stuck
            neighbors = list(all_nodes - node.visited_nodes)
        
        return neighbors
    
    def _select(self, node: MCTSNode) -> MCTSNode:
        """Select child using UCB1."""
        while node.is_fully_expanded and node.children:
            node = max(node.children.values(), key=lambda n: n.ucb1(self._params["exploration"]))
        return node
    
    def _expand(self, node: MCTSNode, graph, all_nodes: Set[NodeId]) -> Optional[MCTSNode]:
        """Expand one untried action."""
        if node.untried_actions is None:
            node.untried_actions = self._get_actions(node, graph, all_nodes)
        
        if not node.untried_actions:
            return None
        
        action = self._rng.choice(node.untried_actions)
        node.untried_actions.remove(action)
        
        new_state = node.state + [action]
        new_visited = node.visited_nodes | {action}
        
        child = MCTSNode(state=new_state, visited_nodes=new_visited, parent=node)
        node.children[action] = child
        
        return child
    
    def _rollout(self, node: MCTSNode, graph, problem, all_nodes: Set[NodeId]) -> float:
        """Random rollout from node to terminal state."""
        state = node.state.copy()
        visited = node.visited_nodes.copy()
        rollout_depth = self._params["rollout_depth"]
        
        for _ in range(rollout_depth):
            if len(visited) == len(all_nodes):
                break
            
            current = state[-1]
            neighbors = [n for n in graph.neighbors(current) if n not in visited]
            
            if not neighbors:
                remaining = list(all_nodes - visited)
                if remaining:
                    neighbors = remaining
                else:
                    break
            
            # Greedy with noise
            if neighbors:
                weights = []
                for n in neighbors:
                    w = graph.get_edge_weight(current, n) if graph.has_edge(current, n) else 1000
                    weights.append(1.0 / (w + 0.01))
                
                total = sum(weights)
                r = self._rng.random() * total
                cumsum = 0
                next_node = neighbors[-1]
                for i, w in enumerate(weights):
                    cumsum += w
                    if cumsum >= r:
                        next_node = neighbors[i]
                        break
                
                state.append(next_node)
                visited.add(next_node)
        
        # Compute cost (reward is negative of cost for minimization)
        cost = 0.0
        for i in range(len(state) - 1):
            if graph.has_edge(state[i], state[i + 1]):
                cost += graph.get_edge_weight(state[i], state[i + 1])
            else:
                cost += 1000
        
        # Penalize incomplete paths
        if len(visited) < len(all_nodes):
            cost += (len(all_nodes) - len(visited)) * 100
        
        # Return reward (higher is better, so negate cost)
        return -cost
    
    def _backpropagate(self, node: MCTSNode, reward: float) -> None:
        """Backpropagate reward up the tree."""
        while node:
            node.visits += 1
            node.total_reward += reward
            node = node.parent
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        n = len(nodes)
        all_nodes = set(nodes)
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.FEASIBLE),
                status=SolverStatus.COMPLETED, runtime_seconds=0,
            )
        
        max_tree_size = self._params["max_tree_size"]
        start_time = time.perf_counter()
        
        # Initialize root
        if problem.start_end.fixed_start:
            start = problem.start_end.fixed_start
        else:
            start = self._rng.choice(nodes)
        
        root = MCTSNode(state=[start], visited_nodes={start})
        tree_size = 1
        
        best_solution: Optional[PathSolution] = None
        best_cost = float('inf')
        convergence = []
        iterations = 0
        
        while True:
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, iterations=iterations):
                break
            
            if tree_size >= max_tree_size:
                break
            
            iterations += 1
            
            # Selection
            node = self._select(root)
            
            # Expansion
            if len(node.visited_nodes) < n:
                child = self._expand(node, graph, all_nodes)
                if child:
                    node = child
                    tree_size += 1
            
            # Rollout
            self._emitter.emit(EventType.ROLLOUT_START, {"depth": len(node.state)})
            reward = self._rollout(node, graph, problem, all_nodes)
            self._emitter.emit(EventType.ROLLOUT_END, {"reward": reward})
            
            # Backpropagation
            self._backpropagate(node, reward)
            
            # Track best complete solution found
            if len(node.visited_nodes) == n:
                path = node.state.copy()
                if problem.start_end.require_cycle:
                    if graph.has_edge(path[-1], path[0]):
                        path = path + [path[0]]
                        cost = sum(graph.get_edge_weight(path[i], path[i+1]) for i in range(len(path)-1))
                    else:
                        continue
                else:
                    cost = sum(graph.get_edge_weight(path[i], path[i+1]) 
                              for i in range(len(path)-1) if graph.has_edge(path[i], path[i+1]))
                
                if cost < best_cost:
                    best_cost = cost
                    best_solution = PathSolution(path=path, cost=cost, quality=SolutionQuality.FEASIBLE)
                    convergence.append((elapsed, best_cost))
                    self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": best_cost})
        
        return SolverResult(
            solution=best_solution,
            status=SolverStatus.COMPLETED,
            runtime_seconds=time.perf_counter() - start_time,
            iterations=iterations,
            nodes_expanded=tree_size,
            solutions_found=1 if best_solution else 0,
            convergence_history=convergence,
        )
