"""Logging setup and execution timing helpers."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

logger = logging.getLogger("openalex_rag")


def setup_logging(log_level: str = "INFO") -> None:
    """Configure structured standard logging for the service.

    Args:
        log_level: Logging threshold name, such as ``"INFO"`` or ``"DEBUG"``.
    """
    logging.basicConfig(
        level=log_level.upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def timed_execution(label: str | None = None) -> Callable:
    """Create a decorator that logs a function's execution duration.

    Args:
        label: Optional operation name used in the log message.

    Returns:
        A decorator that wraps synchronous or asynchronous functions.
    """

    def decorator(func: Callable) -> Callable:
        """Wraps a function with execution-duration logging.

        Args:
            func: Synchronous or asynchronous function to wrap.

        Returns:
            A wrapper that logs elapsed time when the function completes.
        """
        op_name = label or func.__qualname__

        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            """Runs an asynchronous function and logs its execution duration.

            Args:
                *args: Positional arguments passed to the wrapped function.
                **kwargs: Keyword arguments passed to the wrapped function.

            Returns:
                The wrapped function's result.
            """
            start_time = time.perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                duration_ms = (time.perf_counter() - start_time) * 1000
                logger.info(
                    "[TIMER] %s completed in %.2fms", op_name, duration_ms
                )

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            """Runs a synchronous function and logs its execution duration.

            Args:
                *args: Positional arguments passed to the wrapped function.
                **kwargs: Keyword arguments passed to the wrapped function.

            Returns:
                The wrapped function's result.
            """
            start_time = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                duration_ms = (time.perf_counter() - start_time) * 1000
                logger.info(
                    "[TIMER] %s completed in %.2fms", op_name, duration_ms
                )

        import asyncio

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
