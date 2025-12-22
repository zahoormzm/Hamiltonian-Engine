"""
Configuration management for the Hamilton engine.

Provides a centralized, hierarchical configuration system with
environment variable support, file loading, and runtime updates.
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Union
import copy


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    file: Optional[str] = None
    console: bool = True


@dataclass
class GraphConfig:
    """Graph subsystem configuration."""
    default_representation: str = "adjacency_list"
    hash_algorithm: str = "sha256"
    max_nodes_for_matrix: int = 10000


@dataclass
class SolverConfig:
    """Solver configuration."""
    default_timeout: float = 60.0
    default_seed: Optional[int] = None
    enable_events: bool = True
    enable_convergence_tracking: bool = True
    max_iterations: int = 1_000_000


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    parallel_trials: int = 1
    artifact_dir: str = "./experiments/artifacts"
    auto_save: bool = True
    save_graphs: bool = True
    save_solutions: bool = True
    save_events: bool = False  # Can be large


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    default_dpi: int = 150
    default_figsize: tuple = (10, 8)
    colormap: str = "viridis"
    animation_fps: int = 10
    node_size: int = 300
    edge_width: float = 1.0
    font_size: int = 10


@dataclass
class Config:
    """
    Central configuration for the Hamilton engine.
    
    Configuration hierarchy (later overrides earlier):
    1. Default values
    2. Config file (JSON)
    3. Environment variables (HAMILTON_*)
    4. Runtime updates
    
    Example:
        >>> config = Config.load("config.json")
        >>> config.solver.default_timeout = 120.0
        >>> print(config.logging.level)
    """
    
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    # Global random seed for reproducibility
    seed: Optional[int] = None
    
    # Debug mode
    debug: bool = False
    
    @classmethod
    def default(cls) -> Config:
        """Create a config with all default values."""
        return cls()
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> Config:
        """
        Load configuration from a JSON file.
        
        Args:
            path: Path to the configuration file
            
        Returns:
            Config instance with loaded values
        """
        path = Path(path)
        if not path.exists():
            return cls.default()
        
        with open(path, "r") as f:
            data = json.load(f)
        
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Config:
        """Create config from a dictionary."""
        config = cls()
        
        if "logging" in data:
            config.logging = LoggingConfig(**data["logging"])
        if "graph" in data:
            config.graph = GraphConfig(**data["graph"])
        if "solver" in data:
            config.solver = SolverConfig(**data["solver"])
        if "experiment" in data:
            config.experiment = ExperimentConfig(**data["experiment"])
        if "visualization" in data:
            config.visualization = VisualizationConfig(**data["visualization"])
        if "seed" in data:
            config.seed = data["seed"]
        if "debug" in data:
            config.debug = data["debug"]
        
        return config
    
    @classmethod
    def from_env(cls) -> Config:
        """
        Create config from environment variables.
        
        Supports variables like:
        - HAMILTON_DEBUG=true
        - HAMILTON_SEED=42
        - HAMILTON_SOLVER_TIMEOUT=120.0
        - HAMILTON_LOGGING_LEVEL=DEBUG
        """
        config = cls.default()
        
        # Top-level
        if os.getenv("HAMILTON_DEBUG"):
            config.debug = os.getenv("HAMILTON_DEBUG", "").lower() in ("true", "1", "yes")
        if os.getenv("HAMILTON_SEED"):
            config.seed = int(os.getenv("HAMILTON_SEED", "0"))
        
        # Logging
        if os.getenv("HAMILTON_LOGGING_LEVEL"):
            config.logging.level = os.getenv("HAMILTON_LOGGING_LEVEL", "INFO")
        if os.getenv("HAMILTON_LOGGING_FILE"):
            config.logging.file = os.getenv("HAMILTON_LOGGING_FILE")
        
        # Solver
        if os.getenv("HAMILTON_SOLVER_TIMEOUT"):
            config.solver.default_timeout = float(os.getenv("HAMILTON_SOLVER_TIMEOUT", "60"))
        if os.getenv("HAMILTON_SOLVER_SEED"):
            config.solver.default_seed = int(os.getenv("HAMILTON_SOLVER_SEED", "0"))
        
        # Experiment
        if os.getenv("HAMILTON_EXPERIMENT_PARALLEL"):
            config.experiment.parallel_trials = int(os.getenv("HAMILTON_EXPERIMENT_PARALLEL", "1"))
        if os.getenv("HAMILTON_EXPERIMENT_DIR"):
            config.experiment.artifact_dir = os.getenv("HAMILTON_EXPERIMENT_DIR", "./experiments/artifacts")
        
        return config
    
    def save(self, path: Union[str, Path]) -> None:
        """Save configuration to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "logging": asdict(self.logging),
            "graph": asdict(self.graph),
            "solver": asdict(self.solver),
            "experiment": asdict(self.experiment),
            "visualization": asdict(self.visualization),
            "seed": self.seed,
            "debug": self.debug,
        }
    
    def copy(self) -> Config:
        """Create a deep copy of the config."""
        return copy.deepcopy(self)
    
    def merge(self, other: Config) -> Config:
        """
        Merge another config into this one.
        
        Values from `other` override values in `self`.
        """
        result = self.copy()
        other_dict = other.to_dict()
        
        for section, values in other_dict.items():
            if isinstance(values, dict):
                current = getattr(result, section)
                for key, value in values.items():
                    if value is not None:
                        setattr(current, key, value)
            elif values is not None:
                setattr(result, section, values)
        
        return result


# Global configuration instance
_global_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _global_config
    if _global_config is None:
        _global_config = Config.from_env()
    return _global_config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _global_config
    _global_config = config


def configure(**kwargs: Any) -> None:
    """
    Update global configuration with keyword arguments.
    
    Example:
        >>> configure(debug=True, seed=42)
    """
    config = get_config()
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
