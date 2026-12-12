"""Integration tests for FastAPI Web UI server, SSE streaming, and event history."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from PIL import Image

from good_research.agent.runner import ResearchSessionRunner
from good_research.browser.session import NetworkEvent, PageSnapshot
from good_research.config import AppConfig, load_app_config
from good_research.server import build_parser
from good_research.server.app import create_app


class _StubEmbeddings(Embeddings):
    _WORDS = ("报告", "保存", "好评", "落盘", "检索")

    def _vec(self, text: str) -> list[float]:
        base = [1.0 if w in text else 0.0 for w in self._WORDS]
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return base + [digest[i] / 255.0 * 0.1 for i in range(4)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class _StubBrowser:
    warm_up_calls: list[str] = []

    def warm_up(self) -> None:
        self.warm_up_calls.append("warm_up")

    def open_url(self, url: str) -> PageSnapshot:
        return PageSnapshot(
            url=url,
            title="测试商品页",
            platform="taobao",
            login_suspected=False,
            text_preview="商品详情",
        )

    def inspect_dom(self, selector: str | None = None, *, max_images: int = 40) -> dict[str, Any]:
        return {"url": "https://item.taobao.com/item.htm?id=1", "title": "商品", "text": "", "images": [], "links": []}

    def get_network_events(self, url_keyword: str = "", *, limit: int = 20) -> list[NetworkEvent]:
        return []

    def click(self, selector: str) -> str:
        return "https://item.taobao.com/item.htm?id=1"

    def fill(self, selector: str, text: str, *, press_enter: bool = False) -> str:
        return "https://item.taobao.com/item.htm?id=1"

    def read_selector_texts(self, selector: str, *, limit: int = 30) -> list[str]:
        return []

    def scroll_and_screenshot(self, save_path: Path, **kwargs: Any) -> Path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 40), color=(0, 128, 255)).save(save_path)
        return save_path

    def close(self) -> None:
        pass


class _StubTavily:
    def search(self, **kwargs: Any) -> dict[str, Any]:
        return {"results": []}


class _ScriptedLLM(BaseChatModel):
    script: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted-m4"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | BaseTool | Any],
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def _make_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppConfig:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "k1")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "k2")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("TAVILY_API_KEY", "t1")

    agent_dir = tmp_path / "src" / "good_research" / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "Agent.md").write_text("M4_RULE", encoding="utf-8")

    cfg = load_app_config(project_root=tmp_path)
    cfg.ensure_runtime_dirs()
    return cfg


def test_fastapi_web_ui_sse_interrupt_resume_and_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, monkeypatch)
    llm = _ScriptedLLM(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "ask_user", "args": {"question": "请先在浏览器扫码登录"}, "id": "c1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "tool_search", "args": {"query": "保存 报告 截图", "top_k": 5}, "id": "c2"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "browser_scroll_and_screenshot",
                        "args": {"filename": "evidence.png", "auto_slice": False},
                        "id": "c3",
                    },
                    {
                        "name": "save_research_report",
                        "args": {"report_markdown": "# 调研报告\n\n核查结论：品控稳定。"},
                        "id": "c4",
                    },
                ],
            ),
            AIMessage(
                content="调研已完成，请查看右侧报告。",
                additional_kwargs={"reasoning_content": "汇总所有维度的结论"},
                usage_metadata={"input_tokens": 410, "output_tokens": 90, "total_tokens": 500},
            ),
            # Follow-up turn
            AIMessage(content="补充说明：保修期为两年。"),
        ]
    )

    def factory(c: AppConfig) -> ResearchSessionRunner:
        return ResearchSessionRunner(
            c,
            chat_model=llm,
            embeddings=_StubEmbeddings(),
            browser=_StubBrowser(),  # type: ignore[arg-type]
            tavily_client=_StubTavily(),
        )

    app = create_app(cfg, runner_factory=factory)
    with TestClient(app) as client:
        # lifespan 启动阶段就预热了浏览器
        assert len(_StubBrowser.warm_up_calls) >= 1
        assert client.get("/api/health").json() == {"status": "ok"}
        home = client.get("/")
        assert home.status_code == 200
        assert "GoodResearch" in home.text

        created = client.post(
            "/api/tasks",
            json={"product_url": "https://item.taobao.com/item.htm?id=999"},
        ).json()
        task_id = created["task_id"]

        # Read SSE until interrupt
        with client.stream("GET", f"/api/tasks/{task_id}/events?since=0") as resp:
            assert resp.status_code == 200
            body_1 = "".join(resp.iter_text())
        assert "event: interrupt" in body_1
        assert "扫码登录" in body_1

        # Resume after user confirms login
        resumed = client.post(
            f"/api/tasks/{task_id}/resume",
            json={"answer": "已完成登录"},
        ).json()
        offset = resumed["event_offset"]
        with client.stream("GET", f"/api/tasks/{task_id}/events?since={offset}") as resp:
            body_2 = "".join(resp.iter_text())
        assert "event: completed" in body_2
        assert "event: ai_message" in body_2  # AI 文本消息事件（含思考与用量字段）

        detail = client.get(f"/api/tasks/{task_id}").json()
        assert detail["task"]["status"] == "completed"
        assert "品控稳定" in detail["report_markdown"]
        assert "evidence.png" in detail["images"]

        img_resp = client.get(f"/api/tasks/{task_id}/images/evidence.png")
        assert img_resp.status_code == 200
        assert img_resp.content[:4] == b"\x89PNG"

        bad_img = client.get(f"/api/tasks/{task_id}/images/..%5C..%5Csecret.png")
        assert bad_img.status_code in (403, 404)

        # Follow-up question
        followup = client.post(
            f"/api/tasks/{task_id}/messages",
            json={"message": "保修几年？"},
        ).json()
        with client.stream("GET", f"/api/tasks/{task_id}/events?since={followup['event_offset']}") as resp:
            body_3 = "".join(resp.iter_text())
        assert "保修期为两年" in body_3

        tasks_list = client.get("/api/tasks").json()
        assert len(tasks_list) == 1
        assert json.loads(json.dumps(tasks_list[0]))["task_id"] == task_id

        # 历史回放接口：完整事件流（含用户消息、思考、token 用量）已落库
        history = client.get(f"/api/tasks/{task_id}/events/history").json()
        types = [item["event"]["type"] for item in history]
        assert types[0] == "user_message"
        assert "tool_call" in types and "tool_result" in types
        assert "interrupt" in types
        assert types[-1] == "completed"
        assert [item["offset"] for item in history] == list(range(len(history)))
        ai_events = [item["event"] for item in history if item["event"]["type"] == "ai_message"]
        final_ai = next(ev for ev in ai_events if ev["text"].startswith("调研已完成"))
        assert final_ai["thinking"] == "汇总所有维度的结论"
        assert final_ai["usage"] == {"input_tokens": 410, "output_tokens": 90, "total_tokens": 500}
        # 恢复与追问的用户回复也已记录
        user_texts = [item["event"]["text"] for item in history if item["event"]["type"] == "user_message"]
        assert "已完成登录" in user_texts
        assert "保修几年？" in user_texts
        # 不存在的任务返回 404
        assert client.get("/api/tasks/task_missing/events/history").status_code == 404


def test_build_parser_supports_host_and_port() -> None:
    parsed = build_parser().parse_args(["--port", "9000"])
    assert parsed.host == "127.0.0.1"
    assert parsed.port == 9000


def test_event_hub_shutdown_wakes_waiters() -> None:
    from good_research.server.app import TaskEventHub

    hub = TaskEventHub()
    assert hub.is_shutdown is False

    # 等待中的 SSE 会被 shutdown 唤醒：wait_for_events 立即返回空而不等满超时
    import threading
    import time

    result: dict[str, Any] = {}

    def waiter() -> None:
        t0 = time.time()
        result["items"] = hub.wait_for_events("task_x", 0, timeout=5.0)
        result["elapsed"] = time.time() - t0

    t = threading.Thread(target=waiter, daemon=True)
    t.start()
    time.sleep(0.2)
    hub.shutdown()
    t.join(timeout=2)

    assert hub.is_shutdown is True
    assert result["items"] == []
    assert result["elapsed"] < 2  # 远小于 5 秒超时
