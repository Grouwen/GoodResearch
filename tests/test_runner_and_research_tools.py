"""End-to-end M3 integration tests for ResearchSessionRunner and research tools."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from good_research.agent.memory import SkillRegistry
from good_research.agent.runner import ResearchSessionRunner
from good_research.browser.session import NetworkEvent, PageSnapshot
from good_research.config import load_app_config


class _LocalEmbeddings(Embeddings):
    _WORDS = ("好评", "续航", "报告", "落盘", "检索", "工具", "保存", "markdown", "物流")

    def _vec(self, text: str) -> list[float]:
        base = [1.0 if w in text else 0.0 for w in self._WORDS]
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return base + [digest[i] / 255.0 * 0.1 for i in range(4)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class _FakeBrowser:
    def __init__(self) -> None:
        self.opened_urls: list[str] = []

    def open_url(self, url: str) -> PageSnapshot:
        self.opened_urls.append(url)
        return PageSnapshot(
            url=url,
            title="请登录 - 测试电商",
            platform="jd",
            login_suspected=True,
            text_preview="请先扫码登录后查看商品详情与差评",
        )

    def inspect_dom(self, selector: str | None = None, *, max_images: int = 40) -> dict[str, Any]:
        return {"url": "https://item.jd.com/1001.html", "title": "测试商品", "text": "差评1", "images": [], "links": []}

    def get_network_events(self, url_keyword: str = "", *, limit: int = 20) -> list[NetworkEvent]:
        return []

    def click(self, selector: str) -> str:
        return "https://item.jd.com/1001.html"

    def fill(self, selector: str, text: str, *, press_enter: bool = False) -> str:
        return "https://item.jd.com/1001.html"

    def read_selector_texts(self, selector: str, *, limit: int = 30) -> list[str]:
        return []

    def scroll_and_screenshot(self, save_path: Path, **kwargs: Any) -> Path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(b"png")
        return save_path

    def close(self) -> None:
        pass


class _FakeTavily:
    def search(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "results": [
                {
                    "title": "黑猫投诉与知乎评测汇总",
                    "url": "https://www.zhihu.com/question/1",
                    "content": "该型号实际代工厂为某电子厂，半年后续航略有衰减。",
                }
            ]
        }


class _ScriptedRunnerLLM(BaseChatModel):
    script: list[AIMessage]
    bound_snapshots: list[list[str]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-runner"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | BaseTool | Any],
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        self.bound_snapshots.append([t.name for t in tools if hasattr(t, "name")])
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not self.script:
            raise RuntimeError("Simulated LLM outage!")
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def _make_runner_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    (agent_dir / "Agent.md").write_text("NO_WRITE_OPERATIONS", encoding="utf-8")

    cfg = load_app_config(project_root=tmp_path)
    cfg.ensure_runtime_dirs()
    return cfg


def test_builtin_skills_are_discoverable() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    skills = SkillRegistry(repo_root / "skills").list_skills()
    names = {s.name for s in skills}
    assert {
        "product_research_workflow",
        "review_authenticity_audit",
        "company_background_check",
    }.issubset(names)


def test_runner_full_flow_with_interrupt_tool_search_and_experience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_runner_cfg(tmp_path, monkeypatch)
    fake_llm = _ScriptedRunnerLLM(
        script=[
            # 1. Open page -> sees login_suspected=True
            AIMessage(
                content="",
                tool_calls=[{"name": "browser_open_page", "args": {"url": "https://item.jd.com/1001.html"}, "id": "c1"}],
            ),
            # 2. Pause via ask_user for manual login
            AIMessage(
                content="",
                tool_calls=[{"name": "ask_user", "args": {"question": "检测到京东未登录，请扫码后确认"}, "id": "c2"}],
            ),
            # 3. Search hidden tools for dumping positive reviews & saving report
            AIMessage(
                content="",
                tool_calls=[{"name": "tool_search", "args": {"query": "好评 落盘 保存 报告", "top_k": 5}, "id": "c3"}],
            ),
            # 4. Call newly bound extended tools + tavily
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "dump_positive_reviews",
                        "args": {"reviews": [{"text": "续航不错，充一次用好几天。"}]},
                        "id": "c4",
                    },
                    {
                        "name": "tavily_web_search",
                        "args": {"query": "测试品牌 代工厂 黑猫投诉"},
                        "id": "c5",
                    },
                    {
                        "name": "save_research_report",
                        "args": {"report_markdown": "# 商品调研报告\n\n## 结论\n真实口碑良好，注意代工品控。"},
                        "id": "c6",
                    },
                    {
                        "name": "save_experience",
                        "args": {"platform": "jd", "content": "京东差评标签位于评论区顶部。"},
                        "id": "c7",
                    },
                ],
            ),
            # 5. Final summary
            AIMessage(content="已完成商品调研并保存报告。"),
        ]
    )

    runner = ResearchSessionRunner(
        cfg,
        chat_model=fake_llm,
        embeddings=_LocalEmbeddings(),
        browser=_FakeBrowser(),  # type: ignore[arg-type]
        tavily_client=_FakeTavily(),
    )
    try:
        paused = runner.start_research("https://item.jd.com/1001.html")
        assert paused.status == "waiting_user"
        assert "扫码" in (paused.interrupt_question or "")

        completed = runner.resume_research(paused.task_id, "我已扫码登录完成")
        assert completed.status == "completed"
        assert completed.report_path is not None and completed.report_path.is_file()
        assert "已完成商品调研" in completed.reply

        # Tool count is > 12, so tool_search was exposed on step 1, while dump_positive_reviews was hidden initially.
        assert "tool_search" in fake_llm.bound_snapshots[0]
        assert "dump_positive_reviews" not in fake_llm.bound_snapshots[0]
        assert "dump_positive_reviews" in fake_llm.bound_snapshots[3]

        exp_text = runner.experiences.load_experience("jd")
        assert exp_text is not None
        assert "京东差评标签位于评论区顶部" in exp_text
    finally:
        runner.close()


def test_runner_failed_task_does_not_overwrite_experience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_runner_cfg(tmp_path, monkeypatch)
    failing_llm = _ScriptedRunnerLLM(script=[])  # Raises RuntimeError immediately

    runner = ResearchSessionRunner(
        cfg,
        chat_model=failing_llm,
        embeddings=_LocalEmbeddings(),
        browser=_FakeBrowser(),  # type: ignore[arg-type]
        tavily_client=_FakeTavily(),
    )
    try:
        runner.experiences.save_experience("jd", "原有有效经验", written_date="2026-01-15")
        with pytest.raises(RuntimeError):
            runner.start_research("https://item.jd.com/2002.html")

        tasks = runner.db.list_tasks()
        assert len(tasks) == 1
        assert tasks[0].status == "failed"
        assert "Simulated LLM outage" in (tasks[0].error_message or "")

        # Existing experience remains untouched on failed run.
        exp_text = runner.experiences.load_experience("jd")
        assert exp_text is not None
        assert "原有有效经验" in exp_text
        assert "2026-01-15" in exp_text
    finally:
        runner.close()
