"""
Structured logging for the Hamilton engine.

Provides consistent, colorized logging with support for
structured data, timing, and contextual information.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Dict, Generator, Optional

from hamilton.core.config import get_config


# =============================================================================
# Color Codes
# =============================================================================

class Colors:
    """ANSI color codes for terminal output."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    
    # Foreground
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    
    # Bright foreground
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"


LEVEL_COLORS = {
    "DEBUG": Colors.DIM + Colors.CYAN,
    "INFO": Colors.GREEN,
    "WARNING": Colors.YELLOW,
    "ERROR": Colors.BRIGHT_RED,
    "CRITICAL": Colors.BOLD + Colors.BRIGHT_RED,
}

LEVEL_ICONS = {
    "DEBUG": "🔍",
    "INFO": "✨",
    "WARNING": "⚠️ ",
    "ERROR": "❌",
    "CRITICAL": "🔥",
}


# =============================================================================
# Custom Formatter
# =============================================================================

class ColoredFormatter(logging.Formatter):
    """
    Custom formatter with colors, icons, and structured data support.
    """
    
    def __init__(
        self,
        fmt: Optional[str] = None,
        datefmt: Optional[str] = None,
        use_colors: bool = True,
        use_icons: bool = True,
    ):
        super().__init__(fmt, datefmt)
        self.use_colors = use_colors
        self.use_icons = use_icons
    
    def format(self, record: logging.LogRecord) -> str:
        # Add color
        levelname = record.levelname
        if self.use_colors and levelname in LEVEL_COLORS:
            color = LEVEL_COLORS[levelname]
            record.levelname = f"{color}{levelname:8}{Colors.RESET}"
        
        # Add icon
        if self.use_icons and levelname in LEVEL_ICONS:
            record.msg = f"{LEVEL_ICONS[levelname]} {record.msg}"
        
        # Format extra data if present
        if hasattr(record, "data") and record.data:
            data_str = " | ".join(f"{k}={v}" for k, v in record.data.items())
            record.msg = f"{record.msg} | {Colors.DIM}{data_str}{Colors.RESET}"
        
        return super().format(record)


# =============================================================================
# Logger Setup
# =============================================================================

_loggers: Dict[str, logging.Logger] = {}


def get_logger(name: str = "hamilton") -> logging.Logger:
    """
    Get a configured logger instance.
    
    Args:
        name: Logger name (dot-separated hierarchy)
        
    Returns:
        Configured logger instance
    """
    if name in _loggers:
        return _loggers[name]
    
    config = get_config()
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.logging.level.upper()))
    
    # Prevent duplicate handlers
    if not logger.handlers:
        # Console handler
        if config.logging.console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(ColoredFormatter(
                fmt="%(asctime)s │ %(levelname)s │ %(name)s │ %(message)s",
                datefmt="%H:%M:%S",
                use_colors=True,
                use_icons=True,
            ))
            logger.addHandler(console_handler)
        
        # File handler
        if config.logging.file:
            file_handler = logging.FileHandler(config.logging.file)
            file_handler.setFormatter(logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
            logger.addHandler(file_handler)
    
    # Don't propagate to root logger
    logger.propagate = False
    
    _loggers[name] = logger
    return logger


# =============================================================================
# Structured Logging Helpers
# =============================================================================

def log_with_data(
    logger: logging.Logger,
    level: int,
    msg: str,
    **data: Any,
) -> None:
    """Log a message with structured data."""
    extra = {"data": data} if data else {}
    logger.log(level, msg, extra=extra)


def log_info(logger: logging.Logger, msg: str, **data: Any) -> None:
    """Log an info message with optional data."""
    log_with_data(logger, logging.INFO, msg, **data)


def log_debug(logger: logging.Logger, msg: str, **data: Any) -> None:
    """Log a debug message with optional data."""
    log_with_data(logger, logging.DEBUG, msg, **data)


def log_warning(logger: logging.Logger, msg: str, **data: Any) -> None:
    """Log a warning message with optional data."""
    log_with_data(logger, logging.WARNING, msg, **data)


def log_error(logger: logging.Logger, msg: str, **data: Any) -> None:
    """Log an error message with optional data."""
    log_with_data(logger, logging.ERROR, msg, **data)


# =============================================================================
# Timing Utilities
# =============================================================================

@dataclass
class TimingContext:
    """Context for timing operations."""
    name: str
    start_time: float = 0.0
    end_time: float = 0.0
    
    @property
    def elapsed(self) -> float:
        """Elapsed time in seconds."""
        return self.end_time - self.start_time
    
    @property
    def elapsed_ms(self) -> float:
        """Elapsed time in milliseconds."""
        return self.elapsed * 1000


@contextmanager
def log_timing(
    logger: logging.Logger,
    operation: str,
    level: int = logging.INFO,
) -> Generator[TimingContext, None, None]:
    """
    Context manager to log operation timing.
    
    Example:
        >>> with log_timing(logger, "graph construction"):
        ...     build_graph()
        # Logs: "graph construction completed in 123.45ms"
    """
    ctx = TimingContext(name=operation, start_time=time.perf_counter())
    
    try:
        yield ctx
    finally:
        ctx.end_time = time.perf_counter()
        log_with_data(
            logger,
            level,
            f"{operation} completed",
            elapsed_ms=f"{ctx.elapsed_ms:.2f}",
        )


def timed(logger: Optional[logging.Logger] = None) -> Callable:
    """
    Decorator to log function execution time.
    
    Example:
        >>> @timed()
        ... def expensive_operation():
        ...     pass
    """
    def decorator(func: Callable) -> Callable:
        nonlocal logger
        if logger is None:
            logger = get_logger(func.__module__)
        
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with log_timing(logger, f"{func.__name__}()"):
                return func(*args, **kwargs)
        
        return wrapper
    return decorator


# =============================================================================
# Progress Logging
# =============================================================================

class ProgressLogger:
    """
    Simple progress logger for long-running operations.
    
    Example:
        >>> progress = ProgressLogger(logger, "Processing", total=100)
        >>> for i in range(100):
        ...     do_work()
        ...     progress.update()
        >>> progress.finish()
    """
    
    def __init__(
        self,
        logger: logging.Logger,
        operation: str,
        total: Optional[int] = None,
        log_every: int = 10,
    ):
        self.logger = logger
        self.operation = operation
        self.total = total
        self.log_every = log_every
        self.current = 0
        self.start_time = time.perf_counter()
        self._last_log = 0
    
    def update(self, n: int = 1) -> None:
        """Update progress by n steps."""
        self.current += n
        
        # Log at intervals
        if self.current - self._last_log >= self.log_every:
            self._log_progress()
            self._last_log = self.current
    
    def _log_progress(self) -> None:
        """Log current progress."""
        elapsed = time.perf_counter() - self.start_time
        rate = self.current / elapsed if elapsed > 0 else 0
        
        if self.total:
            pct = 100 * self.current / self.total
            eta = (self.total - self.current) / rate if rate > 0 else 0
            log_info(
                self.logger,
                f"{self.operation}",
                progress=f"{pct:.1f}%",
                rate=f"{rate:.1f}/s",
                eta=f"{eta:.1f}s",
            )
        else:
            log_info(
                self.logger,
                f"{self.operation}",
                count=self.current,
                rate=f"{rate:.1f}/s",
            )
    
    def finish(self) -> None:
        """Mark operation as complete."""
        elapsed = time.perf_counter() - self.start_time
        rate = self.current / elapsed if elapsed > 0 else 0
        log_info(
            self.logger,
            f"{self.operation} completed",
            total=self.current,
            elapsed=f"{elapsed:.2f}s",
            rate=f"{rate:.1f}/s",
        )
