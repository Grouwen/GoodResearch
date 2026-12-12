"""Unit tests for skills, experiences, long-term memory, and 20-turn context window."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from good_research.agent.memory import (
    ExperienceManager,
    LongTermMemoryManager,
    SkillRegistry,
    THINK_CLOSE_TAG,
    THINK_OPEN_TAG,
    TurnContextManager,
    extract_usage_from_message,
    split_messages_into_turns,
    split_thinking_and_text,
)
from good_research.config import load_app_config
from good_research.storage.database import SQLiteStorage


def _build_test_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "k1")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "k2")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("TAVILY_API_KEY", "t1")

    agent_md_dir = tmp_path / "src" / "good_research" / "agent"
    agent_md_dir.mkdir(parents=True, exist_ok=True)
    (agent_md_dir / "Agent.md").write_text("STRICT_AGENT_RULE_CHECK", encoding="utf-8")

    cfg = load_app_config(project_root=tmp_path)
    cfg.ensure_runtime_dirs()
    return cfg


def test_skill_registry_progressive_disclosure(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    skill_folder = skills_dir / "ecommerce_review"
    skill_folder.mkdir(parents=True)
    (skill_folder / "SKILL.md").write_text(
        "---\nname: ecommerce_review\ndescription: 电商评论真实性鉴别流程\n---\n\n# 详细步骤\n1. 先看差评。",
        encoding="utf-8",
    )
    (skill_folder / "checklist.txt").write_text("item1", encoding="utf-8")

    registry = SkillRegistry(skills_dir)
    listed = registry.list_skills()
    assert len(listed) == 1
    assert listed[0].name == "ecommerce_review"
    assert listed[0].description == "电商评论真实性鉴别流程"

    full_text = registry.load_skill("ecommerce_review")
    assert "# 详细步骤" in full_text
    assert "checklist.txt" in full_text


def test_experience_manager_save_load_and_update_date(tmp_path: Path) -> None:
    mgr = ExperienceManager(tmp_path / "experiences")
    mgr.save_experience("Taobao", "旧版登录位置在右上角", written_date="2026-01-01")

    listed = mgr.list_experiences()
    assert len(listed) == 1
    assert listed[0].platform == "taobao"
    assert listed[0].updated_at == "2026-01-01"

    mgr.save_experience("taobao", "新版登录弹窗居中", written_date="2026-12-10")
    loaded = mgr.load_experience("taobao")
    assert loaded is not None
    assert "updated_at: 2026-12-10" in loaded
    assert "新版登录弹窗居中" in loaded


def test_long_term_memory_safety(tmp_path: Path) -> None:
    mem = LongTermMemoryManager(tmp_path / "memory")
    mem.write_memory("MEMORY.md", "# 长期记忆索引\n- user_preferences.md")
    assert "user_preferences.md" in mem.get_index()

    with pytest.raises(PermissionError):
        mem.read_memory("../secret.md")

    with pytest.raises(ValueError):
        mem.write_memory("raw.txt", "forbidden")


def test_turn_windowing_and_agent_md_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build_test_config(tmp_path, monkeypatch)
    db = SQLiteStorage(cfg.db_path)
    db.initialize()

    skills = SkillRegistry(cfg.skills_dir)
    experiences = ExperienceManager(cfg.experiences_dir)
    memory = LongTermMemoryManager(cfg.memory_dir)
    ctx_mgr = TurnContextManager(cfg, db, skills, experiences, memory)

    # Create 23 complete turns; turn 22 includes tool calls + tool messages.
    state_messages = []
    for i in range(1, 24):
        state_messages.append(HumanMessage(content=f"用户第{i}轮输入"))
        if i == 22:
            state_messages.append(
                AIMessage(
                    content="",
                    tool_calls=[{"name": "dummy", "args": {}, "id": "c_22"}],
                )
            )
            state_messages.append(ToolMessage(content="工具结果22", tool_call_id="c_22"))
        state_messages.append(AIMessage(content=f"AI第{i}轮回复"))

    turns = split_messages_into_turns(state_messages)
    assert len(turns) == 23
    assert len(turns[21]) == 4  # turn 22 stays grouped together

    llm_msgs, current_turn = ctx_mgr.build_llm_messages(
        state_messages=state_messages,
        task_id="task_1",
        thread_id="thread_1",
        product_url="https://item.jd.com/1.html",
        platform="jd",
    )

    assert current_turn == 23
    assert isinstance(llm_msgs[0], SystemMessage)
    sys_text = str(llm_msgs[0].content)

    # Older turns 1..3 must be listed in system prompt with user inputs only.
    assert "第 23 轮" in sys_text
    assert "第 1 轮用户输入: 用户第1轮输入" in sys_text
    assert "第 3 轮用户输入: 用户第3轮输入" in sys_text
    assert "AI第1轮回复" not in sys_text
    assert "第 4 轮用户输入" not in sys_text  # turns 4..23 are in message window (20 turns)

    # Recent window keeps turns 4..23; turn 1..3 messages must be excluded.
    non_system = llm_msgs[1:]
    joined_non_sys = "\n".join(str(m.content) for m in non_system)
    assert "用户第3轮输入" not in joined_non_sys
    assert "用户第4轮输入" in joined_non_sys
    assert "工具结果22" in joined_non_sys

    # Agent.md must be injected ONLY into the latest turn (turn 23), and not mutate original state.
    assert "STRICT_AGENT_RULE_CHECK" not in str(non_system[0].content)
    assert "STRICT_AGENT_RULE_CHECK" in str(non_system[-2].content)  # turn 23 HumanMessage
    assert "STRICT_AGENT_RULE_CHECK" not in str(state_messages[-2].content)


def test_split_thinking_and_text_variants() -> None:
    # 1. reasoning_content 字段（DeepSeek / GLM 风格）
    msg = AIMessage(content="最终回复", additional_kwargs={"reasoning_content": "先分析评论"})
    thinking, visible = split_thinking_and_text(msg)
    assert thinking == "先分析评论"
    assert visible == "最终回复"

    # 2. Anthropic thinking 内容块
    msg2 = AIMessage(
        content=[{"type": "thinking", "thinking": "逐步推理"}, {"type": "text", "text": "结论"}]
    )
    thinking2, visible2 = split_thinking_and_text(msg2)
    assert thinking2 == "逐步推理"
    assert visible2 == "结论"

    # 3. Qwen 风格 <think> 标签内嵌正文
    msg3 = AIMessage(content=THINK_OPEN_TAG + "先想一想" + THINK_CLOSE_TAG + "实际回答")
    thinking3, visible3 = split_thinking_and_text(msg3)
    assert "先想一想" in thinking3
    assert visible3 == "实际回答"

    # 4. 无任何思考内容时返回空
    msg4 = AIMessage(content="普通回复")
    thinking4, visible4 = split_thinking_and_text(msg4)
    assert thinking4 == ""
    assert visible4 == "普通回复"


def test_extract_usage_from_message_variants() -> None:
    # 1. LangChain 标准 usage_metadata
    msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
    )
    assert extract_usage_from_message(msg) == {
        "input_tokens": 100,
        "output_tokens": 40,
        "total_tokens": 140,
    }

    # 2. OpenAI 兼容 token_usage（prompt/completion 命名）
    msg2 = AIMessage(
        content="ok",
        response_metadata={"token_usage": {"prompt_tokens": 12, "completion_tokens": 8}},
    )
    assert extract_usage_from_message(msg2) == {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
    }

    # 3. 无用量信息
    assert extract_usage_from_message(AIMessage(content="ok")) is None
