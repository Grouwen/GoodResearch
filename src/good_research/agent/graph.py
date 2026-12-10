"""LangGraph orchestration for the GoodResearch product research agent."""

from __future__ import annotations

import json
import sqlite3
from typing import Annotated, Any, Sequence, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from good_research.agent.memory import (
    TurnContextManager,
    extract_text_from_message,
    split_messages_into_turns,
)
from good_research.agent.tools.registry import ToolRegistry
from good_research.config import AppConfig
from good_research.storage.database import SQLiteStorage
from good_research.storage.workspace import TaskWorkspaceManager


def _merge_activated_tools(
    existing: Sequence[str] | None,
    new_items: Sequence[str] | None,
) -> list[str]:
    """Deduplicating reducer preserving activation order for discovered hidden tools."""
    merged: list[str] = []
    seen: set[str] = set()
    for source in (existing or (), new_items or ()):
        for name in source:
            if name and name not in seen:
                seen.add(name)
                merged.append(name)
    return merged


class AgentState(TypedDict, total=False):
    """Persisted LangGraph state for a research conversation thread."""

    messages: Annotated[list[AnyMessage], add_messages]
    task_id: str
    thread_id: str
    product_url: str
    platform: str
    current_turn: int
    activated_tools: Annotated[list[str], _merge_activated_tools]


def create_sqlite_checkpointer(db_path: Any) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Create a thread-safe SqliteSaver checkpointer and return `(saver, connection)`."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def build_agent_graph(
    *,
    config: AppConfig,
    chat_model: BaseChatModel,
    registry: ToolRegistry,
    context_manager: TurnContextManager,
    workspace_manager: TaskWorkspaceManager,
    db: SQLiteStorage,
    checkpointer: Any | None = None,
) -> Any:
    """Compile the LangGraph StateGraph with 20-turn windowing, dynamic tools, and Agent.md."""

    def agent_node(state: AgentState) -> dict[str, Any]:
        task_id = state["task_id"]
        thread_id = state["thread_id"]
        llm_messages, current_turn = context_manager.build_llm_messages(
            state_messages=state.get("messages", []),
            task_id=task_id,
            thread_id=thread_id,
            product_url=state.get("product_url", ""),
            platform=state.get("platform", ""),
        )

        activated = state.get("activated_tools", [])
        bound_tools = registry.get_bound_tools(activated)
        runnable = chat_model.bind_tools(bound_tools) if bound_tools else chat_model
        response = runnable.invoke(llm_messages)
        return {
            "messages": [response],
            "current_turn": current_turn,
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        if not messages:
            return {}
        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return {}

        task_id = state["task_id"]
        truncate_chars = config.user.context.tool_output_truncate_chars
        executable_map = registry.get_executable_map()

        tool_messages: list[ToolMessage] = []
        newly_activated: list[str] = []

        for tool_call in last_msg.tool_calls:
            tool_name = tool_call["name"]
            call_id = tool_call.get("id") or f"call_{len(tool_messages)}"
            args = tool_call.get("args", {})

            tool_obj = executable_map.get(tool_name)
            if tool_obj is None:
                tool_messages.append(
                    ToolMessage(
                        content=f"错误：未知工具 `{tool_name}`。",
                        tool_call_id=call_id,
                        name=tool_name,
                    )
                )
                continue

            if tool_name == "tool_search" and registry.requires_tool_search:
                query = str(args.get("query", ""))
                top_k = int(args.get("top_k", 5))
                matched = registry.search_hidden_tools(query, top_k=top_k)
                newly_activated.extend(t.name for t in matched)

            try:
                raw_result = tool_obj.invoke(args)
            except GraphInterrupt:
                raise
            except Exception as exc:
                raw_result = f"工具 `{tool_name}` 执行失败: {type(exc).__name__}: {exc}"

            if isinstance(raw_result, str):
                text_result = raw_result
            else:
                text_result = json.dumps(raw_result, ensure_ascii=False, default=str)

            # Avoid recursively truncating reads from `read_task_file` when user asks for lines.
            if tool_name == "read_task_file":
                final_text = text_result
            else:
                written = workspace_manager.save_tool_output(
                    task_id=task_id,
                    call_id=str(call_id),
                    content=text_result,
                    truncate_chars=truncate_chars,
                )
                final_text = written.text

            tool_messages.append(
                ToolMessage(
                    content=final_text,
                    tool_call_id=call_id,
                    name=tool_name,
                )
            )

        update: dict[str, Any] = {"messages": tool_messages}
        if newly_activated:
            update["activated_tools"] = newly_activated
        return update

    def finalize_turn_node(state: AgentState) -> dict[str, Any]:
        """Persist the just-completed user turn to SQLite for >20-turn recall."""
        turns = split_messages_into_turns(state.get("messages", []))
        if not turns:
            return {}
        latest_turn = turns[-1]
        turn_number = len(turns)
        first_human = next((m for m in latest_turn if isinstance(m, HumanMessage)), None)
        user_input = extract_text_from_message(first_human) if first_human else ""
        serialized = json.dumps(messages_to_dict(latest_turn), ensure_ascii=False)
        db.save_turn(
            thread_id=state["thread_id"],
            turn_number=turn_number,
            user_input=user_input,
            messages_json=serialized,
        )
        return {"current_turn": turn_number}

    def route_after_agent(state: AgentState) -> str:
        messages = state.get("messages", [])
        if messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls:
            return "tools"
        return "finalize_turn"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("finalize_turn", finalize_turn_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "finalize_turn": "finalize_turn"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("finalize_turn", END)

    return builder.compile(checkpointer=checkpointer)
