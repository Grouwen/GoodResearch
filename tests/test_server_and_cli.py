"""Integration tests for FastAPI Web UI server, SSE streaming, and Rich CLI."""

from __future__ import annotations

import hashlib
import io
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
from rich.console import Console

from good_research.agent.runner import ResearchSessionRunner
from good_research.browser.session import NetworkEvent, PageSnapshot
from good_research.cli import build_parser, list_cli_tasks, run_cli_research
from good_research.config import AppConfig, load_app_config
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
            AIMessage(content="调研已完成，请查看右侧报告。"),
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


def test_cli_research_and_tasks_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, monkeypatch)
    llm = _ScriptedLLM(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "ask_user", "args": {"question": "确认型号"}, "id": "cli_1"}],
            ),
            AIMessage(content="CLI 调研结果：推荐标准版。"),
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

    out_buf = io.StringIO()
    console = Console(file=out_buf, force_terminal=False, width=100)
    result = run_cli_research(
        "https://item.taobao.com/item.htm?id=555",
        config=cfg,
        runner_factory=factory,
        console=console,
        ask_fn=lambda _q: "标准版",
        allow_followup=False,
    )
    assert result.status == "completed"
    assert "推荐标准版" in result.reply
    assert "确认型号" in out_buf.getvalue()

    table_buf = io.StringIO()
    list_cli_tasks(config=cfg, console=Console(file=table_buf, force_terminal=False, width=120))
    assert "taobao" in table_buf.getvalue()
    assert result.task_id in table_buf.getvalue()

    parser = build_parser()
    parsed = parser.parse_args(["serve", "--port", "9000"])
    assert parsed.command == "serve"
    assert parsed.port == 9000
