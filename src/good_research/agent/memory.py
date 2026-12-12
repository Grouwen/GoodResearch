"""Skills, platform experiences, long-term memory, and 20-turn context management."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from good_research.agent.prompts import render_system_prompt
from good_research.config import AppConfig
from good_research.storage.database import SQLiteStorage, TurnSummary

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse simple `key: value` YAML frontmatter without extra dependencies."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    body = text[match.end() :]
    return meta, body


def _validate_slug(value: str, label: str = "name") -> str:
    cleaned = value.strip()
    if not cleaned or not _SAFE_NAME_RE.match(cleaned):
        raise ValueError(f"Invalid {label} {value!r}: must match ^[A-Za-z0-9_-]+$.")
    return cleaned


@dataclass(frozen=True, slots=True)
class SkillMeta:
    """Compact metadata for progressive skill disclosure."""

    name: str
    description: str
    skill_dir: Path
    skill_file: Path


@dataclass(frozen=True, slots=True)
class ExperienceMeta:
    """Metadata summary for a platform experience document."""

    platform: str
    updated_at: str
    file_path: Path


class SkillRegistry:
    """Discovers and loads `agent-skill` formatted skills from `skills/`."""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = skills_dir.resolve()
        self.skills_dir.mkdir(parents=True, exist_ok=True)

    def list_skills(self) -> list[SkillMeta]:
        """List all skills containing a `SKILL.md` file."""
        skills: list[SkillMeta] = []
        for entry in sorted(self.skills_dir.iterdir()):
            if not entry.is_dir():
                continue
            skill_md = entry / "SKILL.md"
            if not skill_md.is_file():
                continue
            raw = skill_md.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw)
            name = meta.get("name") or entry.name
            description = meta.get("description") or ""
            if not description:
                for line in body.splitlines():
                    stripped = line.strip().lstrip("#").strip()
                    if stripped:
                        description = stripped[:120]
                        break
            skills.append(
                SkillMeta(
                    name=name,
                    description=description or "No description provided.",
                    skill_dir=entry,
                    skill_file=skill_md,
                )
            )
        return skills

    def load_skill(self, skill_name: str) -> str:
        """Load full `SKILL.md` content and list auxiliary files in the skill folder."""
        safe_name = _validate_slug(skill_name, label="skill_name")
        target_dir = self.skills_dir / safe_name
        if not target_dir.is_dir():
            for meta in self.list_skills():
                if meta.name == skill_name:
                    target_dir = meta.skill_dir
                    break

        skill_md = target_dir / "SKILL.md"
        if not skill_md.is_file():
            raise FileNotFoundError(f"Skill not found: {skill_name}")

        content = skill_md.read_text(encoding="utf-8")
        aux_files = [
            str(p.relative_to(target_dir)).replace("\\", "/")
            for p in sorted(target_dir.rglob("*"))
            if p.is_file() and p.name != "SKILL.md"
        ]
        if aux_files:
            content += "\n\n## 附属文件\n" + "\n".join(f"- {f}" for f in aux_files)
        return content


class ExperienceManager:
    """Reads, writes, and updates per-platform operation experiences in `experiences/`."""

    def __init__(self, experiences_dir: Path) -> None:
        self.experiences_dir = experiences_dir.resolve()
        self.experiences_dir.mkdir(parents=True, exist_ok=True)

    def list_experiences(self) -> list[ExperienceMeta]:
        """List available platform experience files."""
        items: list[ExperienceMeta] = []
        for path in sorted(self.experiences_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            meta, _ = _parse_frontmatter(raw)
            items.append(
                ExperienceMeta(
                    platform=meta.get("platform") or path.stem,
                    updated_at=meta.get("updated_at") or "",
                    file_path=path,
                )
            )
        return items

    def load_experience(self, platform: str) -> str | None:
        """Load the experience markdown for a platform, or None if not found."""
        safe_platform = _validate_slug(platform.lower(), label="platform")
        path = self.experiences_dir / f"{safe_platform}.md"
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")

    def save_experience(
        self,
        platform: str,
        content: str,
        *,
        written_date: str | None = None,
    ) -> Path:
        """Write or update platform experience with `updated_at` frontmatter date."""
        safe_platform = _validate_slug(platform.lower(), label="platform")
        resolved_date = written_date or date.today().isoformat()
        _, body = _parse_frontmatter(content)
        clean_body = body.strip()
        document = (
            f"---\n"
            f"platform: {safe_platform}\n"
            f"updated_at: {resolved_date}\n"
            f"---\n\n"
            f"{clean_body}\n"
        )
        path = self.experiences_dir / f"{safe_platform}.md"
        path.write_text(document, encoding="utf-8")
        return path


class LongTermMemoryManager:
    """Lightweight Claude-style Markdown memory under `memory/`."""

    def __init__(self, memory_dir: Path) -> None:
        self.memory_dir = memory_dir.resolve()
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        (self.memory_dir / "entities").mkdir(parents=True, exist_ok=True)

    @property
    def index_path(self) -> Path:
        return self.memory_dir / "MEMORY.md"

    def get_index(self) -> str:
        """Return the compact `MEMORY.md` index or a default empty notice."""
        if not self.index_path.is_file():
            return "（暂无长期记忆索引。仅可写入用户调研偏好、品牌/企业实体档案与跨平台索引，严禁写入单次商品原始评论。）"
        content = self.index_path.read_text(encoding="utf-8").strip()
        return content or "（`MEMORY.md` 当前为空。）"

    def _resolve_memory_file(self, relative_path: str) -> Path:
        candidate = (self.memory_dir / relative_path).resolve()
        if not candidate.is_relative_to(self.memory_dir):
            raise PermissionError(f"Access denied outside memory directory: {relative_path}")
        if candidate.suffix.lower() != ".md":
            raise ValueError("Memory files must use the `.md` extension.")
        return candidate

    def read_memory(self, relative_path: str) -> str:
        """Read a Markdown memory file inside `memory/`."""
        target = self._resolve_memory_file(relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"Memory file not found: {relative_path}")
        return target.read_text(encoding="utf-8")

    def write_memory(self, relative_path: str, content: str) -> Path:
        """Write or update a Markdown memory file inside `memory/`."""
        target = self._resolve_memory_file(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target


def extract_text_from_message(message: BaseMessage) -> str:
    """Extract readable plain text from string or multimodal block content."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


THINK_OPEN_TAG = "<" + "think" + ">"
THINK_CLOSE_TAG = "<" + "/" + "think" + ">"
_THINK_TAG_RE = re.compile(
    re.escape(THINK_OPEN_TAG) + r"(.*?)" + re.escape(THINK_CLOSE_TAG), re.DOTALL
)


def split_thinking_and_text(message: BaseMessage) -> tuple[str, str]:
    """Split a message into (reasoning text, visible text).

    Reasoning 来自 provider 的推理字段（`reasoning_content`、Anthropic thinking
    块）以及 Qwen 风格内嵌在正文中的 `` 标签；可见文本会剔除这些标签。
    """
    thinking_parts: list[str] = []

    reasoning_content = message.additional_kwargs.get("reasoning_content")
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        thinking_parts.append(reasoning_content.strip())
    elif isinstance(reasoning_content, list):
        for block in reasoning_content:
            if isinstance(block, dict):
                text = str(block.get("thinking") or block.get("text") or "")
            else:
                text = str(block)
            if text.strip():
                thinking_parts.append(text.strip())

    thinking_blocks: list[Any] = []
    if isinstance(message.content, list):
        thinking_blocks.extend(b for b in message.content if isinstance(b, dict) and b.get("type") == "thinking")
    additional_thinking = message.additional_kwargs.get("thinking")
    if isinstance(additional_thinking, list):
        thinking_blocks.extend(additional_thinking)
    for block in thinking_blocks:
        text = str(block.get("thinking", ""))
        if text.strip():
            thinking_parts.append(text.strip())

    visible = extract_text_from_message(message)
    for match in _THINK_TAG_RE.finditer(visible):
        if match.group(1).strip():
            thinking_parts.append(match.group(1).strip())
    visible = _THINK_TAG_RE.sub("", visible).strip()

    return ("\n\n".join(p for p in thinking_parts if p), visible)


def extract_usage_from_message(message: BaseMessage) -> dict[str, int] | None:
    """Extract token usage (input/output/total) from a message when the provider reports it."""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict) and usage.get("total_tokens"):
        return {
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
    response_meta = getattr(message, "response_metadata", None) or {}
    token_usage = response_meta.get("token_usage") or response_meta.get("usage")
    if isinstance(token_usage, dict):
        input_tokens = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
        output_tokens = int(
            token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0
        )
        total_tokens = int(token_usage.get("total_tokens") or (input_tokens + output_tokens))
        if total_tokens:
            return {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            }
    return None


def split_messages_into_turns(messages: Sequence[BaseMessage]) -> list[list[BaseMessage]]:
    """Group LangChain messages into complete user turns.

    1 user turn = [HumanMessage + all intermediate AIMessage(tool_calls)/ToolMessages + final AIMessage].
    Never splits an AIMessage from its corresponding ToolMessages.
    """
    turns: list[list[BaseMessage]] = []
    current_turn: list[BaseMessage] = []

    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue
        if isinstance(msg, HumanMessage):
            if current_turn:
                turns.append(current_turn)
            current_turn = [msg]
        else:
            if not current_turn:
                current_turn = [msg]
            else:
                current_turn.append(msg)

    if current_turn:
        turns.append(current_turn)
    return turns


def inject_agent_md_into_latest_turn(
    turns: Sequence[Sequence[BaseMessage]],
    agent_md_text: str,
) -> list[BaseMessage]:
    """Return a flattened message list with `Agent.md` injected into the latest turn."""
    if not turns:
        return []

    flattened: list[BaseMessage] = []
    clean_rules = agent_md_text.strip()
    rules_block = f"<agent_rules>\n{clean_rules}\n</agent_rules>" if clean_rules else ""

    last_idx = len(turns) - 1
    for idx, turn in enumerate(turns):
        if idx != last_idx or not rules_block:
            flattened.extend(turn)
            continue

        turn_copy = list(turn)
        injected = False
        for msg_idx, msg in enumerate(turn_copy):
            if isinstance(msg, HumanMessage):
                if isinstance(msg.content, str):
                    new_content: str | list[Any] = f"{msg.content}\n\n{rules_block}"
                elif isinstance(msg.content, list):
                    new_content = [*msg.content, {"type": "text", "text": rules_block}]
                else:
                    new_content = f"{msg.content}\n\n{rules_block}"
                turn_copy[msg_idx] = msg.model_copy(update={"content": new_content})
                injected = True
                break

        if not injected:
            turn_copy.insert(0, HumanMessage(content=rules_block))
        flattened.extend(turn_copy)

    return flattened


class TurnContextManager:
    """Assembles windowed messages, older turn index, skills, memory, and `Agent.md`."""

    def __init__(
        self,
        config: AppConfig,
        db: SQLiteStorage,
        skills: SkillRegistry,
        experiences: ExperienceManager,
        memory: LongTermMemoryManager,
    ) -> None:
        self.config = config
        self.db = db
        self.skills = skills
        self.experiences = experiences
        self.memory = memory

    def load_agent_md(self) -> str:
        """Read `Agent.md` from the agent package."""
        path = self.config.agent_md_path
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")

    def build_llm_messages(
        self,
        *,
        state_messages: Sequence[BaseMessage],
        task_id: str,
        thread_id: str,
        product_url: str = "",
        platform: str = "",
    ) -> tuple[list[BaseMessage], int]:
        """Build `[SystemMessage, ...recent_turns_with_agent_md]` and return `(messages, current_turn)`."""
        all_turns = split_messages_into_turns(state_messages)
        max_recent = self.config.user.context.max_recent_turns
        current_turn_number = max(1, len(all_turns))

        recent_turns = all_turns[-max_recent:] if all_turns else []

        # Collect user inputs older than `max_recent` turns from both in-memory turns and SQLite.
        older_by_turn: dict[int, str] = {}
        cutoff = len(all_turns) - max_recent
        if cutoff > 0:
            for idx in range(cutoff):
                turn_msgs = all_turns[idx]
                first_human = next(
                    (m for m in turn_msgs if isinstance(m, HumanMessage)),
                    None,
                )
                if first_human is not None:
                    older_by_turn[idx + 1] = extract_text_from_message(first_human)

        for row in self.db.get_older_user_inputs(
            thread_id=thread_id,
            current_turn_number=current_turn_number,
            recent_window=max_recent,
        ):
            older_by_turn.setdefault(row.turn_number, row.user_input)

        older_user_inputs = [
            TurnSummary(turn_number=turn_num, user_input=older_by_turn[turn_num])
            for turn_num in sorted(older_by_turn)
        ]

        prompt_context = {
            "task_id": task_id,
            "product_url": product_url,
            "platform": platform,
            "current_turn_number": current_turn_number,
            "max_recent_turns": max_recent,
            "ai_timeout_seconds": self.config.user.customer_service.ai_timeout_seconds,
            "human_trigger_text": self.config.user.customer_service.human_trigger_text,
            "human_timeout_seconds": self.config.user.customer_service.human_timeout_seconds,
            "max_positive_reviews_dump": self.config.user.reviews.max_positive_reviews_dump,
            "tool_output_truncate_chars": self.config.user.context.tool_output_truncate_chars,
            "older_user_inputs": older_user_inputs,
            "skills": self.skills.list_skills(),
            "experiences": self.experiences.list_experiences(),
            "memory_index": self.memory.get_index(),
        }
        system_prompt = render_system_prompt(prompt_context)
        agent_md = self.load_agent_md()
        windowed_messages = inject_agent_md_into_latest_turn(recent_turns, agent_md)

        return [SystemMessage(content=system_prompt), *windowed_messages], current_turn_number
