"""
Result reporters for console and file output.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from hamilton.metrics.collectors import RunMetrics
from hamilton.metrics.statistics import StatisticalAnalysis


class ConsoleReporter:
    """Report results to console with rich formatting."""
    
    # ANSI color codes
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
    
    # Box drawing characters
    H_LINE = "─"
    V_LINE = "│"
    TL = "┌"
    TR = "┐"
    BL = "└"
    BR = "┘"
    T_DOWN = "┬"
    T_UP = "┴"
    T_RIGHT = "├"
    T_LEFT = "┤"
    CROSS = "┼"
    
    @classmethod
    def _bar(cls, value: float, max_value: float, width: int = 20, fill: str = "█", empty: str = "░") -> str:
        """Create a visual bar chart."""
        if max_value <= 0:
            return empty * width
        ratio = min(value / max_value, 1.0)
        filled = int(ratio * width)
        return fill * filled + empty * (width - filled)
    
    @classmethod
    def _colorize(cls, text: str, color: str) -> str:
        return f"{color}{text}{cls.RESET}"
    
    @classmethod
    def _format_number(cls, value: float, precision: int = 2) -> str:
        """Format number with appropriate precision and SI prefix."""
        if value >= 1_000_000:
            return f"{value/1_000_000:.1f}M"
        elif value >= 1_000:
            return f"{value/1_000:.1f}K"
        elif value >= 1:
            return f"{value:.{precision}f}"
        elif value >= 0.001:
            return f"{value*1000:.1f}ms"
        else:
            return f"{value:.2e}"
    
    @staticmethod
    def report_run(metrics: RunMetrics) -> None:
        """Print a single run summary."""
        status = "✅" if metrics.success else "❌"
        print(f"\n{status} {metrics.solver_name} on {metrics.graph_id}")
        print(f"   Runtime: {metrics.runtime_seconds:.3f}s")
        if metrics.solution_cost is not None:
            print(f"   Cost: {metrics.solution_cost:.2f}")
        print(f"   Iterations: {metrics.iterations}")
        if metrics.peak_memory_mb > 0:
            print(f"   Memory: {metrics.peak_memory_mb:.1f} MB")
    
    @classmethod
    def report_comparison(cls, runs: List[RunMetrics]) -> None:
        """Print a rich solver comparison table."""
        comparison = StatisticalAnalysis.compare_solvers(runs)
        
        if not comparison:
            print("No data to compare.")
            return
        
        # Calculate rankings for visual indicators
        rankings_cost = StatisticalAnalysis.rank_solvers(runs, "cost")
        rankings_time = StatisticalAnalysis.rank_solvers(runs, "runtime")
        cost_rank = {s: i+1 for i, (s, _) in enumerate(rankings_cost)}
        time_rank = {s: i+1 for i, (s, _) in enumerate(rankings_time)}
        
        # Get max values for bar charts
        max_cost = max((s["cost_stats"]["mean"] for s in comparison.values() if s.get("cost_stats")), default=1)
        max_time = max((s["runtime_stats"]["mean"] for s in comparison.values() if s.get("runtime_stats")), default=1)
        
        # Header
        print()
        print(f"{cls.BOLD}{cls.CYAN}╔══════════════════════════════════════════════════════════════════════════════════════╗{cls.RESET}")
        print(f"{cls.BOLD}{cls.CYAN}║                          S O L V E R   C O M P A R I S O N                          ║{cls.RESET}")
        print(f"{cls.BOLD}{cls.CYAN}╠══════════════════════════════════════════════════════════════════════════════════════╣{cls.RESET}")
        
        # Column headers
        print(f"{cls.CYAN}║{cls.RESET} {cls.BOLD}{'Solver':<18}{cls.RESET} "
              f"{cls.DIM}│{cls.RESET} {cls.BOLD}{'Runs':^5}{cls.RESET} "
              f"{cls.DIM}│{cls.RESET} {cls.BOLD}{'Success':^7}{cls.RESET} "
              f"{cls.DIM}│{cls.RESET} {cls.BOLD}{'Avg Cost':^10}{cls.RESET} "
              f"{cls.DIM}│{cls.RESET} {cls.BOLD}{'Cost Distribution':^20}{cls.RESET} "
              f"{cls.DIM}│{cls.RESET} {cls.BOLD}{'Avg Time':^9}{cls.RESET} {cls.CYAN}║{cls.RESET}")
        print(f"{cls.CYAN}╠══════════════════════════════════════════════════════════════════════════════════════╣{cls.RESET}")
        
        # Data rows
        for solver, stats in comparison.items():
            # Success rate with color coding
            success_rate = stats['success_rate'] * 100
            if success_rate >= 90:
                success_color = cls.GREEN
            elif success_rate >= 50:
                success_color = cls.YELLOW
            else:
                success_color = cls.RED
            
            # Cost with rank indicator
            if stats.get("cost_stats"):
                cost = stats["cost_stats"]["mean"]
                cost_std = stats["cost_stats"]["std"]
                rank = cost_rank.get(solver, 99)
                if rank == 1:
                    cost_str = f"{cls.GREEN}★{cost:.2f}{cls.RESET}"
                elif rank == 2:
                    cost_str = f"{cls.YELLOW}{cost:.2f}{cls.RESET}"
                else:
                    cost_str = f"{cost:.2f}"
                cost_bar = cls._bar(cost, max_cost, 15)
            else:
                cost_str = f"{cls.DIM}N/A{cls.RESET}"
                cost_bar = cls.DIM + "░" * 15 + cls.RESET
                cost_std = 0
            
            # Time with rank indicator
            if stats.get("runtime_stats"):
                time_val = stats["runtime_stats"]["mean"]
                rank = time_rank.get(solver, 99)
                if rank == 1:
                    time_str = f"{cls.GREEN}⚡{time_val:.2f}s{cls.RESET}"
                else:
                    time_str = f"{time_val:.2f}s"
            else:
                time_str = f"{cls.DIM}N/A{cls.RESET}"
            
            # Print row
            print(f"{cls.CYAN}║{cls.RESET} {solver:<18} "
                  f"{cls.DIM}│{cls.RESET} {stats['runs']:^5} "
                  f"{cls.DIM}│{cls.RESET} {success_color}{success_rate:>5.1f}%{cls.RESET}  "
                  f"{cls.DIM}│{cls.RESET} {cost_str:>10} "
                  f"{cls.DIM}│{cls.RESET} {cls.BLUE}{cost_bar}{cls.RESET}     "
                  f"{cls.DIM}│{cls.RESET} {time_str:>9} {cls.CYAN}║{cls.RESET}")
        
        print(f"{cls.CYAN}╚══════════════════════════════════════════════════════════════════════════════════════╝{cls.RESET}")
        
        # Statistical details section
        print()
        print(f"{cls.BOLD}{cls.MAGENTA}┌─── Statistical Summary ───────────────────────────────────────────────────────────┐{cls.RESET}")
        
        for solver, stats in comparison.items():
            if stats.get("cost_stats"):
                cs = stats["cost_stats"]
                rs = stats["runtime_stats"]
                print(f"{cls.MAGENTA}│{cls.RESET} {cls.BOLD}{solver}{cls.RESET}")
                print(f"{cls.MAGENTA}│{cls.RESET}   Cost    → μ={cs['mean']:.2f}  σ={cs['std']:.2f}  "
                      f"range=[{cs['min']:.2f}, {cs['max']:.2f}]  median={cs['median']:.2f}")
                print(f"{cls.MAGENTA}│{cls.RESET}   Runtime → μ={rs['mean']:.3f}s  σ={rs['std']:.3f}s  "
                      f"range=[{rs['min']:.3f}s, {rs['max']:.3f}s]")
        
        print(f"{cls.MAGENTA}└────────────────────────────────────────────────────────────────────────────────────┘{cls.RESET}")
        
        # Rankings section
        print()
        print(f"{cls.BOLD}{cls.YELLOW}🏆 Rankings{cls.RESET}")
        
        # By cost
        print(f"\n   {cls.BOLD}By Solution Cost:{cls.RESET}")
        medals = ["🥇", "🥈", "🥉"]
        for i, (solver, cost) in enumerate(rankings_cost[:3]):
            medal = medals[i] if i < 3 else f"  {i+1}."
            print(f"      {medal} {solver} ({cost:.2f})")
        
        # By speed
        print(f"\n   {cls.BOLD}By Speed:{cls.RESET}")
        for i, (solver, time) in enumerate(rankings_time[:3]):
            medal = medals[i] if i < 3 else f"  {i+1}."
            print(f"      {medal} {solver} ({time:.3f}s)")
        
        # Winner announcement
        if rankings_cost:
            best_cost_solver = rankings_cost[0][0]
            best_time_solver = rankings_time[0][0]
            
            print()
            if best_cost_solver == best_time_solver:
                print(f"   {cls.BOLD}{cls.GREEN}✨ Overall Winner: {best_cost_solver}{cls.RESET}")
            else:
                print(f"   {cls.GREEN}✨ Best Quality: {best_cost_solver}{cls.RESET}")
                print(f"   {cls.BLUE}⚡ Fastest: {best_time_solver}{cls.RESET}")
        
        print()
    
    @classmethod
    def report_experiment_summary(cls, name: str, runs: List[RunMetrics]) -> None:
        """Print full experiment summary with rich formatting."""
        total = len(runs)
        success = sum(1 for r in runs if r.success)
        
        # Header banner
        print()
        print(f"{cls.BOLD}{cls.WHITE}{'═' * 88}{cls.RESET}")
        print(f"{cls.BOLD}{cls.WHITE}   🔬 EXPERIMENT REPORT: {name.upper()}{cls.RESET}")
        print(f"{cls.BOLD}{cls.WHITE}{'═' * 88}{cls.RESET}")
        
        # Summary stats
        print()
        print(f"   {cls.BOLD}Overview{cls.RESET}")
        print(f"   {'─' * 40}")
        print(f"   Total Runs     : {total}")
        print(f"   Successful     : {success} ({100*success/total:.1f}%)")
        print(f"   Failed         : {total - success}")
        print(f"   Solvers Tested : {len(set(r.solver_name for r in runs))}")
        
        # Memory stats if available
        memory_stats = [r.peak_memory_mb for r in runs if r.peak_memory_mb > 0]
        if memory_stats:
            print(f"   Peak Memory    : {max(memory_stats):.1f} MB (max)")
        
        cls.report_comparison(runs)


class JSONReporter:
    """Report results to JSON files."""
    
    @staticmethod
    def save_runs(runs: List[RunMetrics], path: str) -> None:
        """Save runs to JSON file."""
        data = [
            {
                "solver": r.solver_name,
                "graph": r.graph_id,
                "runtime": r.runtime_seconds,
                "memory_mb": r.peak_memory_mb,
                "cost": r.solution_cost,
                "valid": r.solution_valid,
                "success": r.success,
                "iterations": r.iterations,
                "nodes_expanded": r.nodes_expanded,
            }
            for r in runs
        ]
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @staticmethod
    def save_comparison(runs: List[RunMetrics], path: str) -> None:
        """Save solver comparison to JSON."""
        comparison = StatisticalAnalysis.compare_solvers(runs)
        rankings = StatisticalAnalysis.rank_solvers(runs, "cost")
        
        data = {
            "comparison": comparison,
            "rankings": {
                "by_cost": rankings,
                "by_runtime": StatisticalAnalysis.rank_solvers(runs, "runtime"),
            },
            "total_runs": len(runs),
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
