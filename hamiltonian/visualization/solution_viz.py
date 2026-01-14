"""
Solution visualization for console output.

Provides rich, colorized display of path solutions with statistics and journey view.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from hamilton.graph.base import GraphBase
    from hamilton.core.types import PathSolution, SolverResult


class SolutionVisualizer:
    """Rich console visualization for path solutions."""
    
    # ANSI colors
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    MAGENTA = "\033[95m"
    WHITE = "\033[97m"
    BG_BLUE = "\033[44m"
    BG_GREEN = "\033[42m"
    
    @classmethod
    def display_solution(
        cls,
        solution: "PathSolution",
        graph: "GraphBase",
        result: Optional["SolverResult"] = None,
        title: str = "Solution Found",
        show_journey: bool = True,
        show_stats: bool = True,
        max_display_nodes: int = 30,
    ) -> None:
        """
        Display a solution with rich formatting.
        
        Args:
            solution: The path solution to display
            graph: The underlying graph
            result: Optional solver result with metadata
            title: Display title
            show_journey: Show step-by-step journey
            show_stats: Show statistics panel
            max_display_nodes: Max nodes to display in journey (for large paths)
        """
        path = solution.path
        n = len(path)
        is_cycle = n > 1 and path[0] == path[-1]
        
        # Header
        print()
        icon = "🔄" if is_cycle else "➡️"
        type_name = "HAMILTONIAN CYCLE" if is_cycle else "HAMILTONIAN PATH"
        
        print(f"{cls.BOLD}{cls.CYAN}╔{'═' * 78}╗{cls.RESET}")
        print(f"{cls.BOLD}{cls.CYAN}║{cls.RESET} {icon} {cls.BOLD}{type_name} {title.upper()}{cls.RESET}{' ' * (78 - len(type_name) - len(title) - 5)}{cls.CYAN}║{cls.RESET}")
        print(f"{cls.BOLD}{cls.CYAN}╠{'═' * 78}╣{cls.RESET}")
        
        # Status row
        status_icon = "✅" if solution.is_valid else "⚠️"
        quality = solution.quality.name if solution.quality else "UNKNOWN"
        print(f"{cls.CYAN}║{cls.RESET} Status: {status_icon} {cls.GREEN if solution.is_valid else cls.YELLOW}{quality}{cls.RESET}{' ' * (78 - 12 - len(quality))}{cls.CYAN}║{cls.RESET}")
        
        print(f"{cls.CYAN}╠{'═' * 78}╣{cls.RESET}")
        
        # Key metrics row
        unique_nodes = len(solution.nodes_visited)
        total_edges = n - 1 if n > 0 else 0
        
        print(f"{cls.CYAN}║{cls.RESET}  {cls.BOLD}📊 Key Metrics{cls.RESET}{' ' * 62}{cls.CYAN}║{cls.RESET}")
        print(f"{cls.CYAN}║{cls.RESET}  ┌─────────────────┬─────────────────┬─────────────────┬─────────────────┐  {cls.CYAN}║{cls.RESET}")
        print(f"{cls.CYAN}║{cls.RESET}  │ {cls.BOLD}Total Cost{cls.RESET}      │ {cls.BOLD}Path Length{cls.RESET}     │ {cls.BOLD}Unique Nodes{cls.RESET}    │ {cls.BOLD}Total Edges{cls.RESET}     │  {cls.CYAN}║{cls.RESET}")
        print(f"{cls.CYAN}║{cls.RESET}  ├─────────────────┼─────────────────┼─────────────────┼─────────────────┤  {cls.CYAN}║{cls.RESET}")
        print(f"{cls.CYAN}║{cls.RESET}  │ {cls.GREEN}{solution.cost:>13.2f}{cls.RESET}   │ {n:>13}   │ {unique_nodes:>13}   │ {total_edges:>13}   │  {cls.CYAN}║{cls.RESET}")
        print(f"{cls.CYAN}║{cls.RESET}  └─────────────────┴─────────────────┴─────────────────┴─────────────────┘  {cls.CYAN}║{cls.RESET}")
        
        # Edge statistics
        if total_edges > 0:
            edge_costs = []
            for i in range(n - 1):
                if graph.has_edge(path[i], path[i + 1]):
                    edge_costs.append(graph.get_edge_weight(path[i], path[i + 1]))
            
            if edge_costs:
                avg_cost = sum(edge_costs) / len(edge_costs)
                min_cost = min(edge_costs)
                max_cost = max(edge_costs)
                
                print(f"{cls.CYAN}║{cls.RESET}{' ' * 78}{cls.CYAN}║{cls.RESET}")
                print(f"{cls.CYAN}║{cls.RESET}  {cls.BOLD}📈 Edge Statistics{cls.RESET}{' ' * 58}{cls.CYAN}║{cls.RESET}")
                print(f"{cls.CYAN}║{cls.RESET}  Min: {cls.BLUE}{min_cost:.2f}{cls.RESET}  │  Max: {cls.RED}{max_cost:.2f}{cls.RESET}  │  Avg: {cls.YELLOW}{avg_cost:.2f}{cls.RESET}{' ' * 36}{cls.CYAN}║{cls.RESET}")
        
        # Journey visualization
        if show_journey and n > 0:
            print(f"{cls.CYAN}╠{'═' * 78}╣{cls.RESET}")
            print(f"{cls.CYAN}║{cls.RESET}  {cls.BOLD}🗺️  Journey{cls.RESET}{' ' * 64}{cls.CYAN}║{cls.RESET}")
            print(f"{cls.CYAN}║{cls.RESET}{' ' * 78}{cls.CYAN}║{cls.RESET}")
            
            # Display path with costs
            display_n = min(n, max_display_nodes)
            truncated = n > max_display_nodes
            
            line = "  "
            for i in range(display_n):
                node = path[i]
                
                # Node styling
                if i == 0:
                    node_str = f"{cls.BG_GREEN}{cls.WHITE} {node} {cls.RESET}"  # Start
                elif i == n - 1:
                    node_str = f"{cls.BG_BLUE}{cls.WHITE} {node} {cls.RESET}"   # End
                else:
                    node_str = f"[{node}]"
                
                line += node_str
                
                # Arrow and cost
                if i < display_n - 1:
                    if graph.has_edge(path[i], path[i + 1]):
                        cost = graph.get_edge_weight(path[i], path[i + 1])
                        line += f" {cls.DIM}──{cost:.0f}──▶{cls.RESET} "
                    else:
                        line += f" {cls.RED}──✗──▶{cls.RESET} "
                
                # Wrap lines
                if len(line) > 70 and i < display_n - 1:
                    print(f"{cls.CYAN}║{cls.RESET}{line}{' ' * (78 - len(line) + 10)}{cls.CYAN}║{cls.RESET}")
                    line = "       ↳ "
            
            if len(line) > 2:
                padding = 78 - len(line) + (10 if cls.RESET in line else 0)
                print(f"{cls.CYAN}║{cls.RESET}{line}{' ' * max(0, padding)}{cls.CYAN}║{cls.RESET}")
            
            if truncated:
                print(f"{cls.CYAN}║{cls.RESET}  {cls.DIM}... and {n - max_display_nodes} more nodes{cls.RESET}{' ' * 54}{cls.CYAN}║{cls.RESET}")
        
        # Solver metadata
        if result:
            print(f"{cls.CYAN}╠{'═' * 78}╣{cls.RESET}")
            print(f"{cls.CYAN}║{cls.RESET}  {cls.BOLD}⚙️  Solver Info{cls.RESET}{' ' * 61}{cls.CYAN}║{cls.RESET}")
            print(f"{cls.CYAN}║{cls.RESET}  Runtime: {result.runtime_seconds:.3f}s  │  Iterations: {result.iterations:,}  │  Status: {result.status.name}{' ' * 15}{cls.CYAN}║{cls.RESET}")
            if result.nodes_expanded > 0:
                print(f"{cls.CYAN}║{cls.RESET}  Nodes Expanded: {result.nodes_expanded:,}{' ' * 56}{cls.CYAN}║{cls.RESET}")
        
        # Footer
        print(f"{cls.CYAN}╚{'═' * 78}╝{cls.RESET}")
        print()
    
    @classmethod
    def display_path_compact(
        cls,
        solution: "PathSolution",
        graph: "GraphBase",
        max_nodes: int = 15,
    ) -> None:
        """Display a compact one-line path visualization."""
        path = solution.path
        n = len(path)
        
        is_cycle = n > 1 and path[0] == path[-1]
        icon = "🔄" if is_cycle else "➡️"
        
        if n <= max_nodes:
            path_str = " → ".join(str(p) for p in path)
        else:
            start = " → ".join(str(p) for p in path[:5])
            end = " → ".join(str(p) for p in path[-3:])
            path_str = f"{start} → ... → {end}"
        
        status = f"{cls.GREEN}✅{cls.RESET}" if solution.is_valid else f"{cls.YELLOW}⚠️{cls.RESET}"
        print(f"{icon} {status} Cost: {cls.BOLD}{solution.cost:.2f}{cls.RESET}  │  {path_str}")
    
    @classmethod
    def display_comparison(
        cls,
        solutions: Dict[str, "PathSolution"],
        graph: "GraphBase",
    ) -> None:
        """Display multiple solutions side by side for comparison."""
        print()
        print(f"{cls.BOLD}{cls.MAGENTA}╔{'═' * 78}╗{cls.RESET}")
        print(f"{cls.BOLD}{cls.MAGENTA}║{cls.RESET} 🔍 {cls.BOLD}SOLUTION COMPARISON{cls.RESET}{' ' * 55}{cls.MAGENTA}║{cls.RESET}")
        print(f"{cls.MAGENTA}╠{'═' * 78}╣{cls.RESET}")
        
        print(f"{cls.MAGENTA}║{cls.RESET} {cls.BOLD}{'Solver':<20}{'Cost':>12}{'Length':>10}{'Valid':>10}{'First→Last':>24}{cls.RESET} {cls.MAGENTA}║{cls.RESET}")
        print(f"{cls.MAGENTA}╠{'═' * 78}╣{cls.RESET}")
        
        # Sort by cost
        sorted_items = sorted(solutions.items(), key=lambda x: x[1].cost)
        best_cost = sorted_items[0][1].cost if sorted_items else 0
        
        for i, (name, sol) in enumerate(sorted_items):
            path = sol.path
            first = path[0] if path else "-"
            last = path[-1] if path else "-"
            
            # Highlight best
            if i == 0:
                cost_str = f"{cls.GREEN}🏆 {sol.cost:.2f}{cls.RESET}"
            else:
                gap = ((sol.cost - best_cost) / best_cost * 100) if best_cost > 0 else 0
                cost_str = f"{sol.cost:.2f} (+{gap:.1f}%)"
            
            valid_str = f"{cls.GREEN}✓{cls.RESET}" if sol.is_valid else f"{cls.RED}✗{cls.RESET}"
            route = f"{first} → ... → {last}"
            
            print(f"{cls.MAGENTA}║{cls.RESET} {name:<20}{cost_str:>12}{len(path):>10}{valid_str:>10}{route:>24} {cls.MAGENTA}║{cls.RESET}")
        
        print(f"{cls.MAGENTA}╚{'═' * 78}╝{cls.RESET}")
        print()
