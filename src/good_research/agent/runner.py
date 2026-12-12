"""High-level research session runner coordinating LangGraph, BrowserManager, and SQLite."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from good_research.agent.graph import build_agent_graph, create_sqlite_checkpointer
from good_research.agent.llm import create_chat_model, create_embeddings
from good_research.agent.memory import (
    ExperienceManager,
    LongTermMemoryManager,
    SkillRegistry,
    TurnContextManager,
    extract_text_from_message,
    extract_usage_from_message,
    split_thinking_and_text,
)
from good_research.agent.tools import (
    CoreToolDeps,
    ResearchToolDeps,
    ToolRegistry,
    build_core_tools,
    build_research_tools,
)
from good_research.browser.session import BrowserManager, detect_platform
from good_research.config import AppConfig
from good_research.storage.database import SQLiteStorage, TaskRecord
from good_research.storage.workspace import TaskWorkspaceManager

EventCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True, slots=True)
class SessionRunResult:
    """Result returned after starting, resuming, or continuing a research session."""

    task_id: str
    thread_id: str
    status: str
    reply: str
    interrupt_question: str | None = None
    report_path: Path | None = None


class ResearchSessionRunner:
    """Coordinates all M1-M3 subsystems for CLI and FastAPI execution."""

    def __init__(
        self,
        config: AppConfig,
        *,
        chat_model: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
        browser: BrowserManager | None = None,
        tavily_client: Any | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.config.ensure_runtime_dirs()

        self.db = SQLiteStorage(config.db_path)
        self.db.initialize()
        self.workspace_manager = TaskWorkspaceManager(config.agent_space_dir)
        self.skills = SkillRegistry(config.skills_dir)
        self.experiences = ExperienceManager(config.experiences_dir)
        self.memory = LongTermMemoryManager(config.memory_dir)

        self.chat_model = chat_model or create_chat_model(config.env)
        self.embeddings = embeddings or create_embeddings(config.env)
        self._owns_browser = browser is None
        self.browser = browser or BrowserManager(
            config.browser_profile_dir,
            headless=config.user.browser.headless,
            executable_path=config.browser_executable_path,
            channel=config.user.browser.channel,
            cdp_endpoint=(
                config.user.browser.cdp_endpoint
                if config.user.browser.mode == "cdp"
                else None
            ),
            cdp_auto_launch=config.user.browser.cdp_auto_launch,
            close_on_exit=config.user.browser.close_on_exit,
        )
        self.tavily_client = tavily_client
        self.http_client = http_client

        self._lock = threading.Lock()
        self._checkpointer, self._checkpoint_conn = create_sqlite_checkpointer(config.db_path)
        self._context_manager = TurnContextManager(
            config=self.config,
            db=self.db,
            skills=self.skills,
            experiences=self.experiences,
            memory=self.memory,
        )

    def _build_graph_for_task(self, task_id: str, thread_id: str) -> Any:
        registry = ToolRegistry(embeddings=self.embeddings)
        core_deps = CoreToolDeps(
            task_id=task_id,
            thread_id=thread_id,
            workspace_manager=self.workspace_manager,
            db=self.db,
            skills=self.skills,
            experiences=self.experiences,
            memory=self.memory,
            embeddings=self.embeddings,
        )
        research_deps = ResearchToolDeps(
            task_id=task_id,
            config=self.config,
            workspace_manager=self.workspace_manager,
            db=self.db,
            browser=self.browser,
            chat_model=self.chat_model,
            embeddings=self.embeddings,
            tavily_client=self.tavily_client,
            http_client=self.http_client,
        )

        registry.register_many(build_core_tools(core_deps), is_core=True)
        core_research, extended_research = build_research_tools(research_deps)
        registry.register_many(core_research, is_core=True)
        registry.register_many(extended_research, is_core=False)

        return build_agent_graph(
            config=self.config,
            chat_model=self.chat_model,
            registry=registry,
            context_manager=self._context_manager,
            workspace_manager=self.workspace_manager,
            db=self.db,
            checkpointer=self._checkpointer,
        )

    @staticmethod
    def _emit(on_event: EventCallback | None, event: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(event)

    def _run_graph_stream(
        self,
        *,
        graph: Any,
        graph_input: Any,
        task_id: str,
        thread_id: str,
        on_event: EventCallback | None,
    ) -> SessionRunResult:
        thread_cfg = {"configurable": {"thread_id": thread_id}}
        interrupts_payload: Any = None
        last_ai_reply = ""

        self._emit(on_event, {"type": "status", "task_id": task_id, "status": "running"})

        for chunk in graph.stream(graph_input, config=thread_cfg, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue

            if "__interrupt__" in chunk and chunk["__interrupt__"]:
                interrupts_payload = chunk["__interrupt__"]
                continue

            agent_update = chunk.get("agent")
            if isinstance(agent_update, dict):
                for msg in agent_update.get("messages", []):
                    if isinstance(msg, AIMessage):
                        thinking, visible = split_thinking_and_text(msg)
                        usage = extract_usage_from_message(msg)
                        if msg.tool_calls:
                            self._emit(
                                on_event,
                                {
                                    "type": "tool_call",
                                    "task_id": task_id,
                                    "tools": [
                                        {
                                            "name": tc.get("name", ""),
                                            "args": tc.get("args", {}),
                                        }
                                        for tc in msg.tool_calls
                                    ],
                                    "thinking": thinking,
                                    "usage": usage,
                                },
                            )
                        else:
                            last_ai_reply = visible
                            self._emit(
                                on_event,
                                {
                                    "type": "ai_message",
                                    "task_id": task_id,
                                    "text": visible,
                                    "thinking": thinking,
                                    "usage": usage,
                                },
                            )

            tools_update = chunk.get("tools")
            if isinstance(tools_update, dict):
                results: list[dict[str, str]] = []
                for msg in tools_update.get("messages", []):
                    if isinstance(msg, ToolMessage):
                        text = extract_text_from_message(msg)
                        results.append(
                            {
                                "name": msg.name or "",
                                "preview": text[:300] + ("..." if len(text) > 300 else ""),
                            }
                        )
                if results:
                    self._emit(
                        on_event,
                        {"type": "tool_result", "task_id": task_id, "results": results},
                    )

        if interrupts_payload:
            payload = interrupts_payload[0].value
            question = (
                str(payload.get("question", payload))
                if isinstance(payload, dict)
                else str(payload)
            )
            self.db.update_task(task_id, status="waiting_user")
            self._emit(
                on_event,
                {"type": "interrupt", "task_id": task_id, "question": question},
            )
            return SessionRunResult(
                task_id=task_id,
                thread_id=thread_id,
                status="waiting_user",
                reply="",
                interrupt_question=question,
            )

        if not last_ai_reply:
            snapshot = graph.get_state(thread_cfg)
            messages: list[BaseMessage] = snapshot.values.get("messages", []) if snapshot else []
            if messages:
                last_ai_reply = extract_text_from_message(messages[-1])

        ws = self.workspace_manager.get_workspace(task_id)
        report_path = ws.report_path if ws.report_path.is_file() else None
        self.db.update_task(
            task_id,
            status="completed",
            report_path=report_path,
        )
        self._emit(
            on_event,
            {
                "type": "completed",
                "task_id": task_id,
                "reply": last_ai_reply,
                "report_path": str(report_path) if report_path else None,
            },
        )
        return SessionRunResult(
            task_id=task_id,
            thread_id=thread_id,
            status="completed",
            reply=last_ai_reply,
            report_path=report_path,
        )

    def prepare_task(self, product_url: str) -> TaskRecord:
        """Create workspace and pending task record before starting execution."""
        ws = self.workspace_manager.create_workspace()
        task_id = ws.task_id
        thread_id = f"thread_{uuid.uuid4().hex[:12]}"
        platform = detect_platform(product_url)
        return self.db.create_task(
            task_id=task_id,
            thread_id=thread_id,
            product_url=product_url,
            workspace_dir=ws.root,
            platform=platform,
            status="pending",
        )

    def run_task(
        self,
        task_id: str,
        *,
        user_prompt: str | None = None,
        on_event: EventCallback | None = None,
    ) -> SessionRunResult:
        """Execute a prepared research task by ID."""
        task = self.db.get_task(task_id)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")

        prompt = user_prompt or f"请帮我全面调研这个商品的真实反馈：{task.product_url}"
        with self._lock:
            self.db.update_task(task_id, status="running")
            graph = self._build_graph_for_task(task_id, task.thread_id)
            try:
                return self._run_graph_stream(
                    graph=graph,
                    graph_input={
                        "messages": [HumanMessage(content=prompt)],
                        "task_id": task_id,
                        "thread_id": task.thread_id,
                        "product_url": task.product_url,
                        "platform": task.platform,
                    },
                    task_id=task_id,
                    thread_id=task.thread_id,
                    on_event=on_event,
                )
            except Exception as exc:
                self.db.update_task(task_id, status="failed", error_message=str(exc))
                self._emit(
                    on_event,
                    {"type": "error", "task_id": task_id, "message": str(exc)},
                )
                raise

    def start_research(
        self,
        product_url: str,
        *,
        user_prompt: str | None = None,
        on_event: EventCallback | None = None,
    ) -> SessionRunResult:
        """Create a new task workspace and launch a product research run."""
        task = self.prepare_task(product_url)
        return self.run_task(task.task_id, user_prompt=user_prompt, on_event=on_event)

    def resume_research(
        self,
        task_id: str,
        user_answer: str,
        *,
        on_event: EventCallback | None = None,
    ) -> SessionRunResult:
        """Resume a paused `ask_user` task with the user's answer."""
        task = self.db.get_task(task_id)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")

        with self._lock:
            self.db.update_task(task_id, status="running")
            graph = self._build_graph_for_task(task_id, task.thread_id)
            try:
                return self._run_graph_stream(
                    graph=graph,
                    graph_input=Command(resume=user_answer),
                    task_id=task_id,
                    thread_id=task.thread_id,
                    on_event=on_event,
                )
            except Exception as exc:
                self.db.update_task(task_id, status="failed", error_message=str(exc))
                self._emit(
                    on_event,
                    {"type": "error", "task_id": task_id, "message": str(exc)},
                )
                raise

    def send_followup(
        self,
        task_id: str,
        user_message: str,
        *,
        on_event: EventCallback | None = None,
    ) -> SessionRunResult:
        """Continue an existing research thread with a follow-up user turn."""
        task = self.db.get_task(task_id)
        if task is None:
            raise KeyError(f"Task not found: {task_id}")

        with self._lock:
            self.db.update_task(task_id, status="running")
            graph = self._build_graph_for_task(task_id, task.thread_id)
            try:
                return self._run_graph_stream(
                    graph=graph,
                    graph_input={"messages": [HumanMessage(content=user_message)]},
                    task_id=task_id,
                    thread_id=task.thread_id,
                    on_event=on_event,
                )
            except Exception as exc:
                self.db.update_task(task_id, status="failed", error_message=str(exc))
                self._emit(
                    on_event,
                    {"type": "error", "task_id": task_id, "message": str(exc)},
                )
                raise

    def warm_up_browser(self) -> None:
        """Eagerly launch the persistent browser so the first navigation is instant."""
        warm_up = getattr(self.browser, "warm_up", None)
        if callable(warm_up):
            warm_up()

    def close(self) -> None:
        """Release browser and SQLite checkpointer resources."""
        try:
            if self._owns_browser:
                self.browser.close()
        finally:
            self._checkpoint_conn.close()
