"""Dynamic ToolRegistry implementing the `<= 12` vs `> 12` tool_search rule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from good_research.storage.vectors import ToolVectorIndex

MAX_DIRECT_TOOLS = 12


class _ToolSearchArgs(BaseModel):
    query: str = Field(..., description="要检索的工具能力描述或关键词。")
    top_k: int = Field(default=5, ge=1, le=10, description="最多返回的候选工具数量。")


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """Metadata wrapper for a registered tool."""

    tool: BaseTool
    is_core: bool


class ToolRegistry:
    """Manages core and extended tools, dynamically enabling `tool_search` above 12 tools."""

    def __init__(self, embeddings: Embeddings | None = None) -> None:
        self._embeddings = embeddings
        self._entries: dict[str, RegisteredTool] = {}
        self._tool_index: ToolVectorIndex | None = None
        self._search_tool: BaseTool | None = None

    def register(self, tool: BaseTool, *, is_core: bool = True) -> None:
        """Register a tool as core or extended (hidden when total > 12)."""
        if tool.name == "tool_search":
            raise ValueError("`tool_search` is managed automatically by ToolRegistry.")
        self._entries[tool.name] = RegisteredTool(tool=tool, is_core=is_core)
        self._tool_index = None

    def register_many(self, tools: Iterable[BaseTool], *, is_core: bool = True) -> None:
        """Register multiple tools with the same core/extended flag."""
        for tool in tools:
            self.register(tool, is_core=is_core)

    @property
    def total_tools(self) -> int:
        return len(self._entries)

    @property
    def requires_tool_search(self) -> bool:
        """True only when total registered tools exceed 12."""
        return self.total_tools > MAX_DIRECT_TOOLS

    def core_tools(self) -> list[BaseTool]:
        return [entry.tool for entry in self._entries.values() if entry.is_core]

    def hidden_tools(self) -> list[BaseTool]:
        if not self.requires_tool_search:
            return []
        return [entry.tool for entry in self._entries.values() if not entry.is_core]

    def _ensure_index(self) -> ToolVectorIndex | None:
        hidden = self.hidden_tools()
        if not hidden or self._embeddings is None:
            return None
        if self._tool_index is None:
            self._tool_index = ToolVectorIndex(hidden, self._embeddings)
        return self._tool_index

    def search_hidden_tools(self, query: str, top_k: int = 5) -> list[BaseTool]:
        """Search hidden tools via LangChain vector retriever (with substring fallback)."""
        hidden = self.hidden_tools()
        if not hidden:
            return []

        index = self._ensure_index()
        if index is not None:
            names = index.search_tool_names(query, k=top_k)
            return [self._entries[name].tool for name in names if name in self._entries]

        lowered = query.lower().strip()
        matches = [
            tool
            for tool in hidden
            if lowered in tool.name.lower() or lowered in tool.description.lower()
        ]
        return matches[:top_k]

    def build_tool_search_tool(self) -> BaseTool:
        """Return the `tool_search` tool (only exposed when total_tools > 12)."""
        if self._search_tool is not None:
            return self._search_tool

        registry = self

        def _run_tool_search(query: str, top_k: int = 5) -> str:
            matched = registry.search_hidden_tools(query, top_k=top_k)
            if not matched:
                return f"未检索到匹配 '{query}' 的隐藏工具。"
            lines = ["已检索并激活以下工具（下一轮推理起可直接调用）："]
            for tool in matched:
                lines.append(f"- {tool.name}: {tool.description}")
            return "\n".join(lines)

        self._search_tool = StructuredTool.from_function(
            func=_run_tool_search,
            name="tool_search",
            description=(
                "当需要未在当前工具列表中的扩展能力时，按功能描述检索隐藏工具。"
                "检索命中后，系统会在下一轮自动绑定这些工具的完整 Schema。"
            ),
            args_schema=_ToolSearchArgs,
        )
        return self._search_tool

    def get_bound_tools(self, activated_tool_names: Sequence[str] = ()) -> list[BaseTool]:
        """Return the exact tool list to bind to the LLM for the current inference step."""
        if not self.requires_tool_search:
            return [entry.tool for entry in self._entries.values()]

        bound: dict[str, BaseTool] = {
            entry.tool.name: entry.tool
            for entry in self._entries.values()
            if entry.is_core
        }
        search_tool = self.build_tool_search_tool()
        bound[search_tool.name] = search_tool

        for name in activated_tool_names:
            entry = self._entries.get(name)
            if entry is not None:
                bound[name] = entry.tool

        return list(bound.values())

    def get_executable_map(self) -> dict[str, BaseTool]:
        """Return all tools executable by the graph's tool runner node."""
        mapping = {name: entry.tool for name, entry in self._entries.items()}
        if self.requires_tool_search:
            search_tool = self.build_tool_search_tool()
            mapping[search_tool.name] = search_tool
        return mapping
