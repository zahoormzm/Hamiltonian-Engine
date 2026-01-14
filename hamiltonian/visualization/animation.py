"""
Animation builder for solver visualization.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    from hamilton.graph.base import GraphBase
    from hamilton.core.types import PathSolution
    from hamilton.core.events import Event


class AnimationBuilder:
    """Build animations of solver execution."""
    
    def __init__(
        self,
        figsize: Tuple[int, int] = (10, 8),
        fps: int = 5,
        dpi: int = 100,
    ):
        self.figsize = figsize
        self.fps = fps
        self.dpi = dpi
    
    def create_solution_evolution_gif(
        self,
        graph: "GraphBase",
        solutions: List["PathSolution"],
        output_path: str,
        title: str = "Solution Evolution",
    ) -> None:
        """Create GIF showing evolution of solutions."""
        import matplotlib.pyplot as plt
        from hamilton.visualization.graph_viz import GraphVisualizer
        
        try:
            import imageio
        except ImportError:
            print("imageio not installed. Run: pip install imageio")
            return
        
        visualizer = GraphVisualizer(figsize=self.figsize)
        frames = []
        
        temp_dir = Path(output_path).parent / "temp_frames"
        temp_dir.mkdir(exist_ok=True)
        
        for i, solution in enumerate(solutions):
            frame_title = f"{title}\nIteration {i + 1}, Cost: {solution.cost:.2f}"
            fig = visualizer.plot(graph, solution, title=frame_title)
            
            frame_path = temp_dir / f"frame_{i:04d}.png"
            fig.savefig(frame_path, dpi=self.dpi)
            plt.close(fig)
            
            frames.append(imageio.imread(frame_path))
        
        # Create GIF
        imageio.mimsave(output_path, frames, fps=self.fps)
        
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir)
        
        print(f"Animation saved to {output_path}")
    
    def create_path_building_gif(
        self,
        graph: "GraphBase",
        solution: "PathSolution",
        output_path: str,
        title: str = "Path Construction",
    ) -> None:
        """Create GIF showing step-by-step path construction."""
        import matplotlib.pyplot as plt
        from hamilton.visualization.graph_viz import GraphVisualizer
        
        try:
            import imageio
        except ImportError:
            print("imageio not installed.")
            return
        
        visualizer = GraphVisualizer(figsize=self.figsize)
        frames = []
        
        temp_dir = Path(output_path).parent / "temp_frames"
        temp_dir.mkdir(exist_ok=True)
        
        path = solution.path
        
        for step in range(1, len(path) + 1):
            partial = PathSolution(path=path[:step], cost=0, is_valid=True)
            
            # Calculate partial cost
            cost = 0
            for i in range(step - 1):
                if graph.has_edge(path[i], path[i + 1]):
                    cost += graph.get_edge_weight(path[i], path[i + 1])
            partial.cost = cost
            
            frame_title = f"{title}\nStep {step}/{len(path)}, Cost: {cost:.2f}"
            fig = visualizer.plot(graph, partial, title=frame_title)
            
            frame_path = temp_dir / f"frame_{step:04d}.png"
            fig.savefig(frame_path, dpi=self.dpi)
            plt.close(fig)
            
            frames.append(imageio.imread(frame_path))
        
        # Add final frame multiple times for pause
        for _ in range(self.fps * 2):
            frames.append(frames[-1])
        
        imageio.mimsave(output_path, frames, fps=self.fps)
        
        import shutil
        shutil.rmtree(temp_dir)
        
        print(f"Animation saved to {output_path}")
    
    def save_frames(
        self,
        graph: "GraphBase",
        solutions: List["PathSolution"],
        output_dir: str,
        prefix: str = "frame",
    ) -> List[str]:
        """Save individual frames for later video creation."""
        import matplotlib.pyplot as plt
        from hamilton.visualization.graph_viz import GraphVisualizer
        
        visualizer = GraphVisualizer(figsize=self.figsize)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        frame_paths = []
        
        for i, solution in enumerate(solutions):
            title = f"Iteration {i + 1}, Cost: {solution.cost:.2f}"
            fig = visualizer.plot(graph, solution, title=title)
            
            frame_path = output_path / f"{prefix}_{i:04d}.png"
            fig.savefig(frame_path, dpi=self.dpi)
            plt.close(fig)
            
            frame_paths.append(str(frame_path))
        
        return frame_paths
