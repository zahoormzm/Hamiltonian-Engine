"""
Experiment runner for executing solver comparisons.
"""

from __future__ import annotations
import random
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING
from dataclasses import dataclass

from hamilton.core.types import Budget, SolverResult
from hamilton.metrics.collectors import MetricCollector, RunMetrics
from hamilton.metrics.reporters import ConsoleReporter
from hamilton.solvers.base import SolverRegistry
from hamilton.problem.registry import ProblemRegistry

if TYPE_CHECKING:
    from hamilton.experiments.experiment import Experiment


@dataclass
class ExperimentResults:
    """Results from running an experiment."""
    experiment_id: str
    experiment_name: str
    runs: List[RunMetrics]
    solver_results: Dict[str, List[SolverResult]]
    total_runtime: float
    
    @property
    def success_rate(self) -> float:
        if not self.runs:
            return 0.0
        return sum(1 for r in self.runs if r.success) / len(self.runs)
    
    def by_solver(self, solver: str) -> List[RunMetrics]:
        return [r for r in self.runs if r.solver_name == solver]
    
    def best_solver(self, metric: str = "cost") -> Optional[str]:
        from hamilton.metrics.statistics import StatisticalAnalysis
        rankings = StatisticalAnalysis.rank_solvers(self.runs, metric)
        return rankings[0][0] if rankings else None
    
    def summary(self) -> Dict[str, Any]:
        from hamilton.metrics.statistics import StatisticalAnalysis
        return {
            "experiment_id": self.experiment_id,
            "name": self.experiment_name,
            "total_runs": len(self.runs),
            "success_rate": self.success_rate,
            "total_runtime": self.total_runtime,
            "comparison": StatisticalAnalysis.compare_solvers(self.runs),
        }


class ExperimentRunner:
    """
    Runs experiments and collects results.
    
    Handles:
    - Multi-trial execution
    - Metric collection
    - Artifact storage
    - Progress reporting
    """
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._collector = MetricCollector()
    
    def run(self, experiment: "Experiment") -> ExperimentResults:
        """Run an experiment and return results."""
        from hamilton.experiments.artifacts import ArtifactStore
        
        start_time = time.perf_counter()
        
        if self.verbose:
            print(f"\n🔬 Starting experiment: {experiment.name}")
            print(experiment.summary())
            print("-" * 50)
        
        config = experiment.config
        graphs = experiment.get_graphs()
        
        # Set seed for reproducibility
        if config.random_seed is not None:
            random.seed(config.random_seed)
        
        runs: List[RunMetrics] = []
        solver_results: Dict[str, List[SolverResult]] = {s: [] for s in experiment.solvers}
        
        # Artifact storage
        artifacts = None
        if config.save_artifacts:
            artifacts = ArtifactStore(config.artifact_dir)
            artifacts.save_experiment_spec(experiment)
        
        # Run trials
        for trial in range(config.trials):
            if self.verbose:
                print(f"\n📊 Trial {trial + 1}/{config.trials}")
            
            # Get graph for this trial
            graph_idx = trial % len(graphs)
            graph = graphs[graph_idx]
            graph_id = f"graph_{graph_idx}_{graph.content_hash()[:8]}"
            
            # Create problem
            problem = ProblemRegistry.create(
                experiment.problem_type,
                graph,
                **experiment.problem_kwargs,
            )
            
            # Run each solver
            for solver_name in experiment.solvers:
                if self.verbose:
                    print(f"   Running {solver_name}...", end=" ", flush=True)
                
                try:
                    solver = SolverRegistry.get(solver_name, seed=config.random_seed)
                    
                    self._collector.start_run(solver_name, graph_id)
                    result = solver.solve(problem, experiment.budget)
                    metrics = self._collector.end_run(solver_name, graph_id, result)
                    
                    runs.append(metrics)
                    solver_results[solver_name].append(result)
                    
                    if self.verbose:
                        status = "✅" if result.success else "❌"
                        cost = f"cost={result.solution.cost:.2f}" if result.solution else "no solution"
                        print(f"{status} {cost} ({result.runtime_seconds:.2f}s)")
                    
                    # Save artifacts
                    if artifacts:
                        if config.save_solutions and result.solution:
                            artifacts.save_solution(experiment.id, trial, solver_name, result.solution)
                        if config.save_events and result.events:
                            artifacts.save_events(experiment.id, trial, solver_name, result.events)
                
                except Exception as e:
                    if self.verbose:
                        print(f"❌ Error: {e}")
            
            # Save graph
            if artifacts and config.save_graphs:
                artifacts.save_graph(experiment.id, graph_id, graph)
        
        total_runtime = time.perf_counter() - start_time
        
        results = ExperimentResults(
            experiment_id=experiment.id,
            experiment_name=experiment.name,
            runs=runs,
            solver_results=solver_results,
            total_runtime=total_runtime,
        )
        
        # Save results
        if artifacts:
            artifacts.save_results(experiment.id, results)
        
        # Report
        if self.verbose:
            ConsoleReporter.report_experiment_summary(experiment.name, runs)
        
        return results
    
    def run_multiple(self, experiments: List["Experiment"]) -> Dict[str, ExperimentResults]:
        """Run multiple experiments."""
        results = {}
        for exp in experiments:
            results[exp.id] = self.run(exp)
        return results
