import asyncio

import pytest

from streamrag.thread_manager import ThreadManager
from streamrag.tools import ToolResult


class SlowTool:
    """Controllable tool: sleeps long enough to be cancelled mid-flight."""

    name = "slow"

    def __init__(self) -> None:
        self.started: list[str] = []
        self.completed: list[str] = []

    async def run(self, query: str) -> ToolResult:
        self.started.append(query)
        await asyncio.sleep(0.05)
        self.completed.append(query)
        return ToolResult(query=query, source="slow", hits=[])


@pytest.mark.asyncio
async def test_cancel_on_new_query():
    tool = SlowTool()
    tm = ThreadManager(tool)
    await tm.submit("q1")
    await tm.submit("q2")  # supersede before q1 finishes
    res = await tm.result()

    assert res.query == "q2"
    assert tool.completed == ["q2"]      # q1 was cancelled before completing
    assert "q1" in tm.cancelled
    assert tm.fired == ["q1", "q2"]
    assert tm.max_concurrent == 1        # single-thread invariant


@pytest.mark.asyncio
async def test_single_query_runs_to_completion():
    tool = SlowTool()
    tm = ThreadManager(tool)
    await tm.submit("only")
    res = await tm.result()
    assert res.query == "only"
    assert tool.completed == ["only"]
    assert tm.max_concurrent == 1


@pytest.mark.asyncio
async def test_three_supersessions_keep_one_thread():
    tool = SlowTool()
    tm = ThreadManager(tool)
    for q in ("q1", "q2", "q3"):
        await tm.submit(q)
    res = await tm.result()
    assert res.query == "q3"
    assert tool.completed == ["q3"]
    assert tm.max_concurrent == 1
