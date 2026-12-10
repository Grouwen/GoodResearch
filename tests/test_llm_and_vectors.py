"""Unit tests for LLM adapters, Vision content builder, and LangChain vector retrievers."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from PIL import Image

from good_research.agent.llm import (
    build_vision_message_content,
    create_chat_model,
    create_embeddings,
)
from good_research.config import EnvSettings
from good_research.storage.vectors import PositiveReviewVectorStore, ToolVectorIndex
from good_research.storage.workspace import TaskWorkspaceManager


class DeterministicFakeEmbeddings(Embeddings):
    """Deterministic local embeddings for offline vector store tests."""

    _KEYWORDS = ("电池", "续航", "物流", "客服", "做工", "价格", "快递", "抓取", "登录")

    def _embed(self, text: str) -> list[float]:
        vec = [1.0 if kw in text else 0.0 for kw in self._KEYWORDS]
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        tail = [digest[i] / 255.0 * 0.1 for i in range(4)]
        return vec + tail

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _make_env(provider: str = "openai") -> EnvSettings:
    return EnvSettings(
        llm_provider=provider,  # type: ignore[arg-type]
        llm_base_url="https://example.com/v1",
        llm_api_key="test-llm-key",
        llm_model="test-model",
        embedding_base_url="https://emb.example.com/v1",
        embedding_api_key="test-emb-key",
        embedding_model="text-embedding-3-small",
        tavily_api_key="test-tavily-key",
    )


def test_create_chat_model_supports_openai_and_anthropic() -> None:
    openai_llm = create_chat_model(_make_env("openai"))
    assert isinstance(openai_llm, ChatOpenAI)

    anthropic_llm = create_chat_model(_make_env("anthropic"))
    assert isinstance(anthropic_llm, ChatAnthropic)

    emb = create_embeddings(_make_env("anthropic"))
    assert isinstance(emb, OpenAIEmbeddings)
    # 兼容第三方 OpenAI 端点：必须直接发送字符串而非 token id 数组
    assert emb.check_embedding_ctx_length is False


def test_build_vision_message_content(tmp_path: Path) -> None:
    img_path = tmp_path / "slice_1.png"
    Image.new("RGB", (20, 20), color=(255, 0, 0)).save(img_path)

    blocks = build_vision_message_content("识别商品参数", [img_path])
    assert len(blocks) == 2
    assert blocks[0] == {"type": "text", "text": "识别商品参数"}
    assert blocks[1]["type"] == "image_url"
    assert blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_positive_review_vector_store_and_retriever_tool(tmp_path: Path) -> None:
    manager = TaskWorkspaceManager(tmp_path / "agent_space")
    ws = manager.create_workspace("task_vec")
    manager.append_positive_reviews(
        "task_vec",
        [
            {"text": "电池续航特别耐用，充一次电用一周。", "date": "2026-11-01"},
            {"text": "快递物流非常快，第二天就送到了。", "date": "2026-11-02"},
            {"text": "做工精致，没有异味。", "date": "2026-11-03"},
        ],
    )

    store = PositiveReviewVectorStore(ws, DeterministicFakeEmbeddings())
    added = store.sync_index()
    assert added == 3
    assert store.sync_index() == 0  # idempotent

    results = store.search("电池续航怎么样", k=1)
    assert len(results) == 1
    assert "电池" in results[0].page_content

    retriever_tool = store.as_retriever_tool(k=2)
    assert retriever_tool.name == "search_positive_reviews"
    output = retriever_tool.invoke({"query": "物流快递"})
    assert "快递" in output


def test_tool_vector_index_retrieves_matching_tools() -> None:
    @tool
    def browser_login_helper(url: str) -> str:
        """检查电商网站登录状态并引导登录。"""
        return url

    @tool
    def fetch_review_pages(page: int) -> str:
        """分页抓取商品评论区内容。"""
        return str(page)

    index = ToolVectorIndex(
        [browser_login_helper, fetch_review_pages],
        DeterministicFakeEmbeddings(),
    )
    matched = index.search_tool_names("如何检查登录", k=1)
    assert matched == ["browser_login_helper"]
