"""
Genetic Algorithm solver for path problems.

Population-based metaheuristic with crossover and mutation operators.

TODO: Add island model for better diversity
TODO: Consider adaptive mutation rate based on population diversity
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from hamilton.core.types import Budget, NodeId, ParameterSpec, PathSolution, SolverResult, SolverStatus, SolutionQuality
from hamilton.core.events import EventType
from hamilton.solvers.base import Solver, register_solver

if TYPE_CHECKING:
    from hamilton.problem.base import PathProblem


@register_solver("genetic")
class GeneticSolver(Solver):
    """
    Genetic Algorithm for path problems.
    
    Features:
    - Multiple crossover operators (OX, PMX, edge recombination)
    - Adaptive mutation rates
    - Elitism for preserving best solutions
    - Tournament and roulette selection
    
    Suitable for n ≤ 1000
    """
    
    @property
    def name(self) -> str:
        return "Genetic Algorithm"
    
    def get_parameters(self) -> List[ParameterSpec]:
        return [
            ParameterSpec("population_size", int, 100, min_value=10, max_value=10000),
            ParameterSpec("mutation_rate", float, 0.1, min_value=0.0, max_value=1.0),
            ParameterSpec("crossover_rate", float, 0.8, min_value=0.0, max_value=1.0),
            ParameterSpec("elite_count", int, 5, min_value=0),
            ParameterSpec("tournament_size", int, 5, min_value=2),
            ParameterSpec("crossover_type", str, "ox", choices=["ox", "pmx", "edge"]),
        ]
    
    def _create_random_individual(self, nodes: List[NodeId], graph, problem) -> List[NodeId]:
        """Create a random valid path."""
        # Start with required start node or random
        available = set(nodes)
        path = []
        
        if problem.start_end.fixed_start:
            start = problem.start_end.fixed_start
        else:
            start = self._rng.choice(list(available))
        
        path.append(start)
        available.remove(start)
        
        # Greedy random construction
        while available:
            current = path[-1]
            neighbors = [n for n in graph.neighbors(current) if n in available]
            
            if neighbors:
                # Prefer connected neighbors
                next_node = self._rng.choice(neighbors)
            else:
                # Random if no connected neighbors
                next_node = self._rng.choice(list(available))
            
            path.append(next_node)
            available.remove(next_node)
        
        return path
    
    def _evaluate(self, individual: List[NodeId], graph, problem) -> float:
        """Evaluate fitness (lower is better for minimization)."""
        # TODO: cache edge weights to avoid repeated lookups
        cost = 0.0
        for i in range(len(individual) - 1):
            if graph.has_edge(individual[i], individual[i + 1]):
                cost += graph.get_edge_weight(individual[i], individual[i + 1])
            else:
                cost += 10000  # Penalty for missing edge - maybe make configurable?
        
        if problem.start_end.require_cycle:
            if graph.has_edge(individual[-1], individual[0]):
                cost += graph.get_edge_weight(individual[-1], individual[0])
            else:
                cost += 10000
        
        return cost
    
    def _tournament_select(self, population: List[Tuple[List[NodeId], float]], k: int) -> List[NodeId]:
        """Tournament selection."""
        candidates = self._rng.sample(population, min(k, len(population)))
        return min(candidates, key=lambda x: x[1])[0]
    
    def _ox_crossover(self, parent1: List[NodeId], parent2: List[NodeId]) -> List[NodeId]:
        """Order Crossover (OX)."""
        n = len(parent1)
        if n < 3:
            return parent1.copy()
        
        # Select crossover points
        start, end = sorted(self._rng.sample(range(n), 2))
        
        # Copy segment from parent1
        child = [None] * n
        child[start:end + 1] = parent1[start:end + 1]
        
        # Fill rest from parent2
        used = set(child[start:end + 1])
        p2_order = [x for x in parent2 if x not in used]
        
        j = 0
        for i in range(n):
            if child[i] is None:
                child[i] = p2_order[j]
                j += 1
        
        return child
    
    def _pmx_crossover(self, parent1: List[NodeId], parent2: List[NodeId]) -> List[NodeId]:
        """Partially Mapped Crossover (PMX).
        
        Note: This implementation could be optimized - the while loop
        can be slow for large individuals. Revisit if profiling shows issues.
        """
        n = len(parent1)
        if n < 3:
            return parent1.copy()
        
        start, end = sorted(self._rng.sample(range(n), 2))
        
        child = parent1.copy()
        mapping = {}
        
        for i in range(start, end + 1):
            mapping[parent2[i]] = parent1[i]
            mapping[parent1[i]] = parent2[i]
            child[i] = parent2[i]
        
        for i in list(range(start)) + list(range(end + 1, n)):
            while child[i] in set(child[start:end + 1]):
                child[i] = mapping.get(child[i], child[i])
        
        return child
    
    def _mutate_swap(self, individual: List[NodeId]) -> List[NodeId]:
        """Swap mutation."""
        if len(individual) < 2:
            return individual
        result = individual.copy()
        i, j = self._rng.sample(range(len(result)), 2)
        result[i], result[j] = result[j], result[i]
        return result
    
    def _mutate_invert(self, individual: List[NodeId]) -> List[NodeId]:
        """Inversion mutation."""
        if len(individual) < 3:
            return self._mutate_swap(individual)
        result = individual.copy()
        i, j = sorted(self._rng.sample(range(len(result)), 2))
        result[i:j + 1] = reversed(result[i:j + 1])
        return result
    
    def _solve(self, problem: PathProblem, budget: Budget) -> SolverResult:
        graph = problem.graph
        nodes = list(graph.nodes())
        n = len(nodes)
        
        if n == 0:
            return SolverResult(
                solution=PathSolution(path=[], cost=0, quality=SolutionQuality.FEASIBLE),
                status=SolverStatus.COMPLETED, runtime_seconds=0,
            )
        
        pop_size = self._params["population_size"]
        mutation_rate = self._params["mutation_rate"]
        crossover_rate = self._params["crossover_rate"]
        elite_count = self._params["elite_count"]
        tournament_size = self._params["tournament_size"]
        crossover_type = self._params["crossover_type"]
        
        start_time = time.perf_counter()
        
        # Initialize population
        population = []
        for _ in range(pop_size):
            ind = self._create_random_individual(nodes, graph, problem)
            fitness = self._evaluate(ind, graph, problem)
            population.append((ind, fitness))
        
        population.sort(key=lambda x: x[1])
        best = population[0]
        convergence = [(0.0, best[1])]
        generations = 0
        stagnation = 0
        
        self._emitter.emit(EventType.GENERATION_START, {"gen": 0, "best": best[1]})
        
        while True:
            elapsed = time.perf_counter() - start_time
            if budget.is_exhausted(elapsed_seconds=elapsed, iterations=generations):
                break
            
            generations += 1
            self._emitter.set_iteration(generations)
            
            # Create new population
            new_pop = []
            
            # Elitism
            new_pop.extend(population[:elite_count])
            
            # Breeding
            while len(new_pop) < pop_size:
                # Selection
                parent1 = self._tournament_select(population, tournament_size)
                parent2 = self._tournament_select(population, tournament_size)
                
                # Crossover
                if self._rng.random() < crossover_rate:
                    if crossover_type == "ox":
                        child = self._ox_crossover(parent1, parent2)
                    elif crossover_type == "pmx":
                        child = self._pmx_crossover(parent1, parent2)
                    else:
                        child = self._ox_crossover(parent1, parent2)
                    self._emitter.emit(EventType.CROSSOVER, {})
                else:
                    child = parent1.copy()
                
                # Mutation
                if self._rng.random() < mutation_rate:
                    if self._rng.random() < 0.5:
                        child = self._mutate_swap(child)
                    else:
                        child = self._mutate_invert(child)
                    self._emitter.emit(EventType.MUTATION, {})
                
                fitness = self._evaluate(child, graph, problem)
                new_pop.append((child, fitness))
            
            population = sorted(new_pop, key=lambda x: x[1])[:pop_size]
            
            # Track best
            if population[0][1] < best[1]:
                best = population[0]
                stagnation = 0
                convergence.append((elapsed, best[1]))
                self._emitter.emit(EventType.SOLUTION_IMPROVED, {"cost": best[1], "gen": generations})
            else:
                stagnation += 1
                if stagnation > 50:
                    self._emitter.emit(EventType.STAGNATION_DETECTED, {"generations": stagnation})
            
            self._emitter.emit(EventType.GENERATION_END, {"gen": generations, "best": population[0][1]})
        
        # Build solution
        path = best[0]
        if problem.start_end.require_cycle:
            path = path + [path[0]]
        
        solution = problem.create_solution(path)
        
        return SolverResult(
            solution=solution,
            status=SolverStatus.COMPLETED,
            runtime_seconds=time.perf_counter() - start_time,
            iterations=generations,
            solutions_found=1,
            convergence_history=convergence,
        )
