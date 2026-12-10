"""LangChain Retriever wrappers for positive review retrieval and tool discovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, StructuredTool, create_retriever_tool
from langchain_core.vectorstores import InMemoryVectorStore

from good_research.storage.workspace import TaskWorkspace


class PositiveReviewVectorStore:
    """Task-scoped Chroma vector store for text-only positive product reviews."""

    def __init__(self, workspace: TaskWorkspace, embeddings: Embeddings) -> None:
        self.workspace = workspace
        self.embeddings = embeddings
        self._collection_name = f"positive_reviews_{workspace.task_id}"
        self._indexed_marker_path = workspace.vector_store_dir / "indexed_count.txt"
        self._store: Chroma | None = None

    def _get_store(self) -> Chroma:
        if self._store is None:
            self._store = Chroma(
                collection_name=self._collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.workspace.vector_store_dir),
            )
        return self._store

    def _read_indexed_count(self) -> int:
        if not self._indexed_marker_path.exists():
            return 0
        raw = self._indexed_marker_path.read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else 0

    def _write_indexed_count(self, count: int) -> None:
        self.workspace.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self._indexed_marker_path.write_text(str(count), encoding="utf-8")

    def sync_index(self) -> int:
        """Incrementally index newly appended lines from `positive_reviews.jsonl`."""
        jsonl_path = self.workspace.positive_reviews_path
        if not jsonl_path.exists():
            return 0

        raw_lines = [
            line.strip()
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        already_indexed = self._read_indexed_count()
        if len(raw_lines) <= already_indexed:
            return 0

        docs: list[Document] = []
        ids: list[str] = []
        for idx in range(already_indexed, len(raw_lines)):
            record = json.loads(raw_lines[idx])
            text = str(record.get("text", "")).strip()
            if not text:
                continue
            metadata: dict[str, str] = {"review_index": str(idx + 1)}
            if record.get("date"):
                metadata["date"] = str(record["date"])
            if record.get("sku"):
                metadata["sku"] = str(record["sku"])
            docs.append(Document(page_content=text, metadata=metadata))
            ids.append(f"review_{idx}")

        if docs:
            self._get_store().add_documents(documents=docs, ids=ids)
        self._write_indexed_count(len(raw_lines))
        return len(docs)

    def as_retriever(self, k: int = 5) -> BaseRetriever:
        """Return a LangChain BaseRetriever backed by Chroma."""
        self.sync_index()
        return self._get_store().as_retriever(search_kwargs={"k": k})

    def search(self, query: str, k: int = 5) -> list[Document]:
        """Sync index and run semantic retrieval over positive reviews."""
        self.sync_index()
        if self._read_indexed_count() == 0:
            return []
        retriever = self._get_store().as_retriever(search_kwargs={"k": k})
        return retriever.invoke(query)

    def as_retriever_tool(self, k: int = 5) -> StructuredTool:
        """Create a LangChain retriever tool for positive reviews."""
        self.sync_index()
        retriever = self._get_store().as_retriever(search_kwargs={"k": k})
        return create_retriever_tool(
            retriever=retriever,
            name="search_positive_reviews",
            description=(
                "使用向量检索查询当前任务已落盘的纯文字好评内容。"
                "适合核实特定优点、使用场景或对比差评中的争议点。"
            ),
        )


class ToolVectorIndex:
    """In-memory LangChain vector retriever indexing hidden tools for `tool_search`."""

    def __init__(self, tools: Sequence[BaseTool], embeddings: Embeddings) -> None:
        self._embeddings = embeddings
        self._store = InMemoryVectorStore(embedding=embeddings)
        self._tools_by_name: dict[str, BaseTool] = {}
        if tools:
            docs: list[Document] = []
            for tool in tools:
                self._tools_by_name[tool.name] = tool
                schema_hint = ""
                if getattr(tool, "args_schema", None) is not None:
                    schema_fields = getattr(tool.args_schema, "model_fields", {})
                    if schema_fields:
                        schema_hint = " 参数: " + ", ".join(schema_fields.keys())
                content = f"工具名称: {tool.name}\n功能描述: {tool.description}{schema_hint}"
                docs.append(
                    Document(
                        page_content=content,
                        metadata={"tool_name": tool.name},
                    )
                )
            self._store.add_documents(docs)

    def as_retriever(self, k: int = 5) -> BaseRetriever:
        """Return a LangChain BaseRetriever for hidden tools."""
        return self._store.as_retriever(search_kwargs={"k": max(1, k)})

    def search_tool_names(self, query: str, k: int = 5) -> list[str]:
        """Retrieve top-k matching hidden tool names."""
        if not self._tools_by_name:
            return []
        effective_k = min(max(1, k), len(self._tools_by_name))
        retriever = self.as_retriever(k=effective_k)
        docs = retriever.invoke(query)
        seen: set[str] = set()
        result: list[str] = []
        for doc in docs:
            name = str(doc.metadata.get("tool_name", ""))
            if name and name in self._tools_by_name and name not in seen:
                seen.add(name)
                result.append(name)
        return result
