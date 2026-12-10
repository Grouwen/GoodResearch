"""Core tools for GoodResearch Agent (interaction, files, memory, skills, retrieval)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, tool
from langgraph.types import interrupt

from good_research.agent.memory import (
    ExperienceManager,
    LongTermMemoryManager,
    SkillRegistry,
)
from good_research.storage.database import SQLiteStorage
from good_research.storage.vectors import PositiveReviewVectorStore
from good_research.storage.workspace import TaskWorkspaceManager


@dataclass(frozen=True, slots=True)
class CoreToolDeps:
    """Dependencies injected into core M2 tools for a single research session/task."""

    task_id: str
    thread_id: str
    workspace_manager: TaskWorkspaceManager
    db: SQLiteStorage
    skills: SkillRegistry
    experiences: ExperienceManager
    memory: LongTermMemoryManager
    embeddings: Embeddings


def build_core_tools(deps: CoreToolDeps) -> list[BaseTool]:
    """Create the core tool set bound to the active task and storage context."""

    @tool
    def ask_user(question: str) -> str:
        """向用户提问、请求确认偏好，或提示用户亲自处理浏览器登录/滑块验证码。

        当遇到以下情况时必须调用本工具：
        1. 电商网站未登录或出现扫码/滑块/验证码拦截，需要用户接管浏览器操作；
        2. 商品链接不明确或存在多种规格型号需要用户指定；
        3. 需要用户补充调研重点。
        """
        answer = interrupt({"type": "ask_user", "question": question})
        if isinstance(answer, dict):
            return str(answer.get("answer", json.dumps(answer, ensure_ascii=False)))
        return str(answer)

    @tool
    def search_positive_reviews(query: str, top_k: int = 5) -> str:
        """使用向量检索查询当前任务已落盘的纯文字好评内容。

        适合核实某项宣传卖点、长期口碑表现或对比差评中的争议点。
        """
        workspace = deps.workspace_manager.get_workspace(deps.task_id)
        store = PositiveReviewVectorStore(workspace, deps.embeddings)
        docs = store.search(query=query, k=max(1, min(top_k, 20)))
        if not docs:
            return "当前任务尚未落盘任何好评文本，或未检索到相关好评。"
        lines = [f"共召回 {len(docs)} 条相关好评："]
        for i, doc in enumerate(docs, start=1):
            meta = ", ".join(f"{k}={v}" for k, v in doc.metadata.items() if v)
            prefix = f"[{i}] ({meta}) " if meta else f"[{i}] "
            lines.append(f"{prefix}{doc.page_content}")
        return "\n".join(lines)

    @tool
    def read_task_file(file_path: str, start_line: int = 1, end_line: int = 200) -> str:
        """按行号分页读取当前任务工作空间（`agent_space/<task_id>/`）内的落盘文件。

        当工具结果因过长被截断落盘时，使用此工具读取完整细节。
        """
        return deps.workspace_manager.read_file_lines(
            task_id=deps.task_id,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
        )

    @tool
    def read_turn_history(turn_number: int) -> str:
        """读取早于最近 20 轮的指定历史轮次完整交互记录（含用户输入、工具调用与回复）。"""
        record = deps.db.get_turn(thread_id=deps.thread_id, turn_number=turn_number)
        if record is None:
            return f"未找到第 {turn_number} 轮的历史记录。"
        return (
            f"=== 第 {record.turn_number} 轮完整记录 ===\n"
            f"用户输入: {record.user_input}\n"
            f"消息详情(JSON): {record.messages_json}"
        )

    @tool
    def load_skill(skill_name: str) -> str:
        """按需加载指定技能的完整 `SKILL.md` 指引（渐进式披露）。"""
        return deps.skills.load_skill(skill_name)

    @tool
    def read_experience(platform: str) -> str:
        """读取指定网购平台已沉淀的操作经验（登录、评论区、客服入口定位等）。"""
        content = deps.experiences.load_experience(platform)
        if content is None:
            return f"暂无平台 `{platform}` 的历史经验记录。"
        return content

    @tool
    def save_experience(platform: str, content: str) -> str:
        """保存或更新指定网购平台的操作经验并自动记录当前日期。

        注意：仅可在调研任务成功完成时总结写入，中途报错失败的任务严禁调用此工具。
        """
        path = deps.experiences.save_experience(platform=platform, content=content)
        return f"已更新平台 `{platform}` 经验至 {path}。"

    @tool
    def read_memory(relative_path: str) -> str:
        """读取 `memory/` 目录下的指定长期记忆 Markdown 文件（如 `MEMORY.md` 或 `user_preferences.md`）。"""
        return deps.memory.read_memory(relative_path)

    @tool
    def write_memory(relative_path: str, content: str) -> str:
        """写入或更新 `memory/` 目录下的轻量长期记忆 Markdown 文件。

        仅允许记录用户调研偏好、品牌/企业关键档案与跨平台索引；严禁写入单次商品原始评论。
        """
        path = deps.memory.write_memory(relative_path, content)
        return f"已更新长期记忆文件: {path}"

    return [
        ask_user,
        search_positive_reviews,
        read_task_file,
        read_turn_history,
        load_skill,
        read_experience,
        save_experience,
        read_memory,
        write_memory,
    ]
