"""Memory service used by the local harness chat path and the memory proxy."""
from __future__ import annotations

from pathlib import Path

from .executor import MemoryExecutor
from .store import MemoryStore, OFF_LINE
from .tools import MEMORY_TOOLS, MEMORY_OFF_LINE


class MemoryService:
    """Small facade over the store and executor."""

    def __init__(self, store: MemoryStore | None = None, *, path: str | Path | None = None,
                 env: dict | None = None, today=None) -> None:
        self.store = store or MemoryStore(path=path, env=env, today=today)
        self.executor = MemoryExecutor(self.store, today=today)

    @property
    def enabled(self) -> bool:
        return self.store.enabled

    def tool_schemas(self) -> list[dict]:
        return list(MEMORY_TOOLS) if self.store.enabled else []

    @property
    def tool_names(self) -> list[str]:
        return [tool["function"]["name"] for tool in self.tool_schemas()]

    def prompt_block(self) -> str:
        return self.store.prompt_block()

    def off_line(self) -> str:
        return OFF_LINE if not self.store.enabled else ""

    def execute(self, name: str, arguments: dict, messages: list[dict]) -> dict:
        if not self.store.enabled and name in {"memory_search", "memory_list", "memory_save", "memory_forget"}:
            return {"status": "memory_off", "message": MEMORY_OFF_LINE}
        return self.executor.execute(name, arguments, messages)

    def status(self) -> dict:
        return self.store.status()
