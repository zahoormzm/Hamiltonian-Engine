"""
Artifact storage for experiment results.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from hamilton.core.types import PathSolution
from hamilton.core.events import Event

if TYPE_CHECKING:
    from hamilton.graph.base import GraphBase
    from hamilton.experiments.experiment import Experiment
    from hamilton.experiments.runner import ExperimentResults


class ArtifactStore:
    """
    Store and retrieve experiment artifacts.
    
    Directory structure:
    {base_dir}/
      {experiment_id}/
        spec.json
        results.json
        graphs/
          {graph_id}.json
        solutions/
          trial_{n}_{solver}.json
        events/
          trial_{n}_{solver}.json
    """
    
    def __init__(self, base_dir: str = "./experiments/artifacts"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
    
    def _exp_dir(self, experiment_id: str) -> Path:
        path = self.base_dir / experiment_id
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    def save_experiment_spec(self, experiment: "Experiment") -> None:
        """Save experiment specification."""
        path = self._exp_dir(experiment.id) / "spec.json"
        with open(path, 'w') as f:
            json.dump(experiment.to_dict(), f, indent=2)
    
    def save_graph(self, experiment_id: str, graph_id: str, graph: "GraphBase") -> None:
        """Save a graph."""
        graphs_dir = self._exp_dir(experiment_id) / "graphs"
        graphs_dir.mkdir(exist_ok=True)
        
        path = graphs_dir / f"{graph_id}.json"
        with open(path, 'w') as f:
            json.dump(graph.to_dict(), f, indent=2)
    
    def save_solution(self, experiment_id: str, trial: int, solver: str, solution: PathSolution) -> None:
        """Save a solution."""
        solutions_dir = self._exp_dir(experiment_id) / "solutions"
        solutions_dir.mkdir(exist_ok=True)
        
        path = solutions_dir / f"trial_{trial}_{solver}.json"
        with open(path, 'w') as f:
            json.dump({
                "path": solution.path,
                "cost": solution.cost,
                "quality": solution.quality.name,
                "is_valid": solution.is_valid,
            }, f, indent=2)
    
    def save_events(self, experiment_id: str, trial: int, solver: str, events: List[Event]) -> None:
        """Save solver events."""
        events_dir = self._exp_dir(experiment_id) / "events"
        events_dir.mkdir(exist_ok=True)
        
        path = events_dir / f"trial_{trial}_{solver}.json"
        with open(path, 'w') as f:
            json.dump([e.to_dict() for e in events], f, indent=2)
    
    def save_results(self, experiment_id: str, results: "ExperimentResults") -> None:
        """Save experiment results summary."""
        path = self._exp_dir(experiment_id) / "results.json"
        with open(path, 'w') as f:
            json.dump(results.summary(), f, indent=2)
    
    def load_experiment_spec(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Load experiment specification."""
        path = self._exp_dir(experiment_id) / "spec.json"
        if not path.exists():
            return None
        with open(path, 'r') as f:
            return json.load(f)
    
    def load_results(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Load experiment results."""
        path = self._exp_dir(experiment_id) / "results.json"
        if not path.exists():
            return None
        with open(path, 'r') as f:
            return json.load(f)
    
    def list_experiments(self) -> List[str]:
        """List all stored experiment IDs."""
        return [d.name for d in self.base_dir.iterdir() if d.is_dir()]
    
    def delete_experiment(self, experiment_id: str) -> None:
        """Delete an experiment and its artifacts."""
        import shutil
        exp_dir = self._exp_dir(experiment_id)
        if exp_dir.exists():
            shutil.rmtree(exp_dir)
