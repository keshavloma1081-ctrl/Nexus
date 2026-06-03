"""
Retry helpers built on tenacity.

Key design: the retry predicate checks NexusError.retryable, not just exception type.
This means AuthError (retryable=False) is NEVER retried even though it inherits
from NetworkError, which is in the default retryable set.

Usage:
    @with_retries(retryable_exceptions=(NetworkError, RateLimitError))
    async def call_external_api(...):
        ...

Or inline:
    result = await retry_async(my_coro(), label="search.fetch")
"""
from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any, Callable, Sequence, Type, TypeVar

from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
    after_log,
)

from nexus.core.errors import NexusError, NetworkError, RateLimitError, ToolTimeoutError
from nexus.core.logging import get_logger

log = get_logger(__name__)
_stdlib_log = logging.getLogger("nexus.retry")

F = TypeVar("F", bound=Callable[..., Any])

_DEFAULT_RETRYABLE: tuple[Type[Exception], ...] = (
    NetworkError,
    RateLimitError,
    ToolTimeoutError,
    asyncio.TimeoutError,
    ConnectionError,
)


def _should_retry(exc: BaseException) -> bool:
    """
    Retry predicate that respects NexusError.retryable.

    If the exception is a NexusError subclass with retryable=False
    (e.g. AuthError, ToolInputError), we do NOT retry it even if its
    parent class is in the retryable set.
    """
    if isinstance(exc, NexusError):
        return exc.retryable
    # For non-NexusError exceptions (e.g. ConnectionError, asyncio.TimeoutError)
    # retry them if they're in the default retryable set
    return isinstance(exc, _DEFAULT_RETRYABLE)


def with_retries(
    *,
    retryable_exceptions: Sequence[Type[Exception]] = _DEFAULT_RETRYABLE,
    max_attempts: int = 4,
    wait_min: float = 1.0,
    wait_max: float = 60.0,
    wait_multiplier: float = 2.0,
    label: str | None = None,
) -> Callable[[F], F]:
    """
    Decorator that adds async retry logic with exponential backoff.

    The retry predicate checks NexusError.retryable, so AuthError
    (retryable=False) will not be retried even if NetworkError is in
    retryable_exceptions.
    """
    def decorator(fn: F) -> F:
        _label = label or fn.__qualname__

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            attempt = 0
            async for attempt_ctx in AsyncRetrying(
                retry=retry_if_exception(_should_retry),
                stop=stop_after_attempt(max_attempts),
                wait=wait_exponential(
                    multiplier=wait_multiplier, min=wait_min, max=wait_max
                ),
                before_sleep=before_sleep_log(_stdlib_log, logging.WARNING),
                after=after_log(_stdlib_log, logging.DEBUG),
                reraise=True,
            ):
                with attempt_ctx:
                    attempt += 1
                    if attempt > 1:
                        log.warning(
                            "retry.attempt",
                            label=_label,
                            attempt=attempt,
                            max_attempts=max_attempts,
                        )
                    return await fn(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


async def retry_async(
    coro: Any,
    *,
    max_attempts: int = 4,
    wait_min: float = 1.0,
    wait_max: float = 60.0,
    label: str = "unnamed",
) -> Any:
    """
    One-shot inline retry helper (no decorator needed).

    Example::

        result = await retry_async(fetch_url(url), label="scraper.fetch")
    """
    async for attempt_ctx in AsyncRetrying(
        retry=retry_if_exception(_should_retry),
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=2.0, min=wait_min, max=wait_max),
        reraise=True,
    ):
        with attempt_ctx:
            return await coro
