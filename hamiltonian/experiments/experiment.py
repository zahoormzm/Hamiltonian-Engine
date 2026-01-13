"""
Experiment specification and configuration.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union
import hashlib
import json

from hamilton.core.types import Budget
from hamilton.graph.base import GraphBase
from hamilton.problem.base import PathProblem


@dataclass
class ExperimentConfig:
    """Configuration for experiment execution."""
    trials: int = 10
    parallel: bool = False
    save_artifacts: bool = True
    save_graphs: bool = True
    save_solutions: bool = True
    save_events: bool = False
    artifact_dir: str = "./experiments/artifacts"
    random_seed: Optional[int] = None


@dataclass
class Experiment:
    """
    Experiment specification for reproducible solver evaluation.
    
    An experiment defines:
    - What graphs to test on
    - What solvers to run
    - How many trials
    - What constraints to apply
    """
    name: str
    graphs: Union[List[GraphBase], Callable[[], GraphBase]]
    solvers: List[str]
    problem_type: str = "hamiltonian_path"
    problem_kwargs: Dict[str, Any] = field(default_factory=dict)
    budget: Budget = field(default_factory=lambda: Budget(time_seconds=60))
    config: ExperimentConfig = field(default_factory=ExperimentConfig)
    description: str = ""
    tags: List[str] = field(default_factory=list)
    
    @property
    def id(self) -> str:
        """Unique experiment ID based on configuration."""
        data = json.dumps({
            "name": self.name,
            "solvers": sorted(self.solvers),
            "problem_type": self.problem_type,
            "trials": self.config.trials,
            "seed": self.config.random_seed,
        }, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()[:12]
    
    def get_graphs(self) -> List[GraphBase]:
        """Get the list of graphs for this experiment."""
        if callable(self.graphs):
            return [self.graphs() for _ in range(self.config.trials)]
        return self.graphs
    
    def summary(self) -> str:
        """Return experiment summary."""
        lines = [
            f"Experiment: {self.name}",
            f"  ID: {self.id}",
            f"  Problem: {self.problem_type}",
            f"  Solvers: {', '.join(self.solvers)}",
            f"  Trials: {self.config.trials}",
            f"  Budget: {self.budget.time_seconds}s",
        ]
        if self.description:
            lines.append(f"  Description: {self.description}")
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize experiment specification."""
        return {
            "id": self.id,
            "name": self.name,
            "solvers": self.solvers,
            "problem_type": self.problem_type,
            "problem_kwargs": self.problem_kwargs,
            "budget_seconds": self.budget.time_seconds,
            "trials": self.config.trials,
            "seed": self.config.random_seed,
            "description": self.description,
            "tags": self.tags,
        }


def create_scaling_experiment(
    name: str,
    graph_generator: str,
    sizes: List[int],
    solvers: List[str],
    generator_kwargs: Optional[Dict[str, Any]] = None,
    **exp_kwargs: Any,
) -> Experiment:
    """Create an experiment to study solver scaling behavior."""
    from hamilton.graph.generators import GraphGenerator
    
    generator_kwargs = generator_kwargs or {}
    
    def make_graphs():
        graphs = []
        for n in sizes:
            g = GraphGenerator.from_spec(graph_generator, n=n, **generator_kwargs)
            graphs.append(g)
        return graphs
    
    return Experiment(
        name=name,
        graphs=make_graphs(),
        solvers=solvers,
        description=f"Scaling study: {graph_generator} from n={min(sizes)} to n={max(sizes)}",
        tags=["scaling", graph_generator],
        **exp_kwargs,
    )


def create_comparison_experiment(
    name: str,
    graphs: List[GraphBase],
    solvers: List[str],
    **exp_kwargs: Any,
) -> Experiment:
    """Create an experiment comparing solvers on fixed graphs."""
    return Experiment(
        name=name,
        graphs=graphs,
        solvers=solvers,
        description=f"Solver comparison on {len(graphs)} graphs",
        tags=["comparison"],
        **exp_kwargs,
    )
