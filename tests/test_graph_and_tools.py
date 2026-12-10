"""Integration tests for ToolRegistry (>12 rule), dynamic tool binding, truncation, and ask_user."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.types import Command

from good_research.agent.graph import build_agent_graph, create_sqlite_checkpointer
from good_research.agent.memory import (
    ExperienceManager,
    LongTermMemoryManager,
    SkillRegistry,
    TurnContextManager,
)
from good_research.agent.tools import CoreToolDeps, ToolRegistry, build_core_tools
from good_research.config import load_app_config
from good_research.storage.database import SQLiteStorage
from good_research.storage.workspace import TaskWorkspaceManager


class _FakeEmbeddings(Embeddings):
    """Local deterministic embeddings for offline LangGraph tool tests."""

    _KEYWORDS = ("企业", "工商", "行政", "处罚", "公司", "登录", "评论")

    def _embed(self, text: str) -> list[float]:
        vec = [1.0 if kw in text else 0.0 for kw in self._KEYWORDS]
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return vec + [digest[i] / 255.0 * 0.1 for i in range(4)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class ScriptedToolChatModel(BaseChatModel):
    """Fake chat model recording bound tool schemas and replaying scripted AIMessages."""

    script: list[AIMessage]
    bound_tool_snapshots: list[list[str]] = []
    invoked_messages: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | BaseTool | Any],
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        names = [
            t.name if hasattr(t, "name") else str(t)
            for t in tools
        ]
        self.bound_tool_snapshots.append(names)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.invoked_messages.append(messages)
        reply = self.script.pop(0)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _setup_env_and_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, truncate_chars: int = 4000):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "k1")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "k2")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("TAVILY_API_KEY", "t1")

    user_cfg = tmp_path / "user_config.json"
    user_cfg.write_text(
        f'{{"context": {{"max_recent_turns": 20, "tool_output_truncate_chars": {truncate_chars}}}}}',
        encoding="utf-8",
    )
    agent_dir = tmp_path / "src" / "good_research" / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "Agent.md").write_text("CORE_SAFETY_RULES", encoding="utf-8")

    cfg = load_app_config(project_root=tmp_path, user_config_file=user_cfg)
    cfg.ensure_runtime_dirs()
    return cfg


def test_tool_registry_12_threshold_rule() -> None:
    embeddings = _FakeEmbeddings()
    registry = ToolRegistry(embeddings=embeddings)

    for i in range(12):
        @tool
        def _t(x: str = "") -> str:
            """Core tool."""
            return x

        _t.name = f"core_{i}"
        registry.register(_t, is_core=(i < 9))

    # <= 12: expose all 12 tools, do NOT expose tool_search
    assert registry.requires_tool_search is False
    bound_12 = {t.name for t in registry.get_bound_tools()}
    assert len(bound_12) == 12
    assert "tool_search" not in bound_12

    # > 12: keep core tools + tool_search, hide non-core until activated
    @tool
    def extra_company_lookup(name: str) -> str:
        """查询公司营业执照与司法涉诉信息。"""
        return name

    registry.register(extra_company_lookup, is_core=False)
    assert registry.total_tools == 13
    assert registry.requires_tool_search is True

    bound_13 = {t.name for t in registry.get_bound_tools()}
    assert "tool_search" in bound_13
    assert "extra_company_lookup" not in bound_13

    bound_after_search = {t.name for t in registry.get_bound_tools(["extra_company_lookup"])}
    assert "extra_company_lookup" in bound_after_search


def test_graph_dynamic_tool_search_and_large_output_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_env_and_cfg(tmp_path, monkeypatch, truncate_chars=250)
    db = SQLiteStorage(cfg.db_path)
    db.initialize()
    ws_mgr = TaskWorkspaceManager(cfg.agent_space_dir)
    ws_mgr.create_workspace("task_g1")
    db.create_task("task_g1", "thread_g1", "https://example.com/item", ws_mgr.agent_space_dir / "task_g1")

    embeddings = _FakeEmbeddings()
    deps = CoreToolDeps(
        task_id="task_g1",
        thread_id="thread_g1",
        workspace_manager=ws_mgr,
        db=db,
        skills=SkillRegistry(cfg.skills_dir),
        experiences=ExperienceManager(cfg.experiences_dir),
        memory=LongTermMemoryManager(cfg.memory_dir),
        embeddings=embeddings,
    )
    registry = ToolRegistry(embeddings=embeddings)
    registry.register_many(build_core_tools(deps), is_core=True)

    # Add 4 extended tools so total = 13 (> 12)
    @tool
    def fetch_company_details(company: str) -> str:
        """查询企业工商信息与历史行政处罚记录。"""
        return "\n".join(f"{company} 详情记录第 {i} 行" for i in range(1, 30))

    registry.register(fetch_company_details, is_core=False)
    for idx in range(3):
        @tool
        def _filler(arg: str = "") -> str:
            """扩展占位工具。"""
            return arg

        _filler.name = f"ext_filler_{idx}"
        registry.register(_filler, is_core=False)

    assert registry.requires_tool_search is True

    fake_llm = ScriptedToolChatModel(
        script=[
            # Step 1: discover hidden company tool
            AIMessage(
                content="",
                tool_calls=[{"name": "tool_search", "args": {"query": "企业工商"}, "id": "call_ts"}],
            ),
            # Step 2: invoke newly bound hidden tool (returns > 80 chars -> dumped to disk)
            AIMessage(
                content="",
                tool_calls=[{"name": "fetch_company_details", "args": {"company": "测试公司"}, "id": "call_big"}],
            ),
            # Step 3: finish
            AIMessage(content="调研完成，已读取公司信息。"),
        ]
    )

    saver, conn = create_sqlite_checkpointer(cfg.db_path)
    try:
        ctx_mgr = TurnContextManager(
            cfg, db, deps.skills, deps.experiences, deps.memory
        )
        graph = build_agent_graph(
            config=cfg,
            chat_model=fake_llm,
            registry=registry,
            context_manager=ctx_mgr,
            workspace_manager=ws_mgr,
            db=db,
            checkpointer=saver,
        )

        result = graph.invoke(
            {
                "messages": [HumanMessage(content="调研这个商品")],
                "task_id": "task_g1",
                "thread_id": "thread_g1",
                "product_url": "https://example.com/item",
            },
            config={"configurable": {"thread_id": "thread_g1"}},
        )
    finally:
        conn.close()

    # Verify dynamic schema binding between step 1 and step 2
    assert "tool_search" in fake_llm.bound_tool_snapshots[0]
    assert "fetch_company_details" not in fake_llm.bound_tool_snapshots[0]
    assert "fetch_company_details" in fake_llm.bound_tool_snapshots[1]

    # Verify large output was dumped to disk and truncated in ToolMessage
    dump_file = ws_mgr.get_workspace("task_g1").tool_outputs_dir / "call_big.txt"
    assert dump_file.is_file()
    assert "测试公司 详情记录第 29 行" in dump_file.read_text(encoding="utf-8")

    # Verify completed turn was persisted in SQLite
    saved_turn = db.get_turn("thread_g1", 1)
    assert saved_turn is not None
    assert saved_turn.user_input == "调研这个商品"
    assert result["messages"][-1].content == "调研完成，已读取公司信息。"


def test_graph_ask_user_interrupt_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_env_and_cfg(tmp_path, monkeypatch)
    db = SQLiteStorage(cfg.db_path)
    db.initialize()
    ws_mgr = TaskWorkspaceManager(cfg.agent_space_dir)
    ws_mgr.create_workspace("task_ask")

    embeddings = _FakeEmbeddings()
    deps = CoreToolDeps(
        task_id="task_ask",
        thread_id="thread_ask",
        workspace_manager=ws_mgr,
        db=db,
        skills=SkillRegistry(cfg.skills_dir),
        experiences=ExperienceManager(cfg.experiences_dir),
        memory=LongTermMemoryManager(cfg.memory_dir),
        embeddings=embeddings,
    )
    registry = ToolRegistry(embeddings=embeddings)
    registry.register_many(build_core_tools(deps), is_core=True)

    fake_llm = ScriptedToolChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "ask_user", "args": {"question": "请在浏览器扫码登录"}, "id": "call_ask"}],
            ),
            AIMessage(content="收到已登录通知，继续调研。"),
        ]
    )

    saver, conn = create_sqlite_checkpointer(cfg.db_path)
    try:
        ctx_mgr = TurnContextManager(
            cfg, db, deps.skills, deps.experiences, deps.memory
        )
        graph = build_agent_graph(
            config=cfg,
            chat_model=fake_llm,
            registry=registry,
            context_manager=ctx_mgr,
            workspace_manager=ws_mgr,
            db=db,
            checkpointer=saver,
        )
        thread_cfg = {"configurable": {"thread_id": "thread_ask"}}

        paused = graph.invoke(
            {
                "messages": [HumanMessage(content="调研淘宝商品")],
                "task_id": "task_ask",
                "thread_id": "thread_ask",
            },
            config=thread_cfg,
        )
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["question"] == "请在浏览器扫码登录"

        resumed = graph.invoke(Command(resume="已完成登录"), config=thread_cfg)
    finally:
        conn.close()

    assert resumed["messages"][-1].content == "收到已登录通知，继续调研。"
    turn = db.get_turn("thread_ask", 1)
    assert turn is not None
    assert "已完成登录" in turn.messages_json
