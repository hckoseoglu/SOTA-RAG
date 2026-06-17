"""Single-thread tool-call manager: cancel-on-new-query (CLAUDE.md §3).

Invariant: at most ONE tool call runs at a time. Submitting a new query cancels
any in-flight call for the previous query before starting the new one. There is
no reflector (that belongs to the Fixed-Interval method, which we do NOT build).
`max_concurrent` is tracked so the pipeline can assert it never exceeds 1.
"""
from __future__ import annotations

import asyncio

from .tools import Tool, ToolResult


class ThreadManager:
    def __init__(self, tool: Tool) -> None:
        self.tool = tool
        self._task: asyncio.Task[ToolResult] | None = None
        self.current_query: str | None = None
        self.fired: list[str] = []        # queries actually dispatched
        self.cancelled: list[str] = []    # queries whose in-flight call was cancelled
        self._active = 0
        self.max_concurrent = 0

    async def _run(self, query: str) -> ToolResult:
        self._active += 1
        self.max_concurrent = max(self.max_concurrent, self._active)
        try:
            return await self.tool.run(query)
        finally:
            self._active -= 1

    async def submit(self, query: str) -> None:
        """Cancel any in-flight call, then dispatch `query`."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                self.cancelled.append(self.current_query)  # type: ignore[arg-type]
        self.current_query = query
        self.fired.append(query)
        self._task = asyncio.create_task(self._run(query))

    def in_flight(self) -> bool:
        return self._task is not None and not self._task.done()

    async def result(self) -> ToolResult | None:
        """Await and return the current (most recent) query's result."""
        if self._task is None:
            return None
        return await self._task
