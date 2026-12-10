"""Task-isolated workspace management under `agent_space/<task_id>/`."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True, slots=True)
class TaskWorkspace:
    """Paths for a single research task workspace."""

    task_id: str
    root: Path
    images_dir: Path
    tool_outputs_dir: Path
    vector_store_dir: Path
    positive_reviews_path: Path
    report_path: Path


@dataclass(frozen=True, slots=True)
class ToolOutputWriteResult:
    """Result of saving or passing through a tool's output."""

    truncated: bool
    text: str
    file_path: Path | None
    total_chars: int


def _validate_safe_identifier(raw_id: str, label: str = "identifier") -> str:
    cleaned = raw_id.strip()
    if not cleaned or not _SAFE_ID_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid {label} {raw_id!r}: must match ^[A-Za-z0-9_-]+$."
        )
    return cleaned


class TaskWorkspaceManager:
    """Manages isolated per-task directories inside `agent_space/`."""

    def __init__(self, agent_space_dir: Path) -> None:
        self.agent_space_dir = agent_space_dir.resolve()
        self.agent_space_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def generate_task_id() -> str:
        """Generate a sortable, filesystem-safe task ID."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_uid = uuid.uuid4().hex[:8]
        return f"task_{ts}_{short_uid}"

    def _build_workspace_paths(self, task_id: str) -> TaskWorkspace:
        safe_id = _validate_safe_identifier(task_id, label="task_id")
        root = (self.agent_space_dir / safe_id).resolve()
        if not root.is_relative_to(self.agent_space_dir):
            raise ValueError(f"Resolved workspace escapes agent_space: {root}")
        return TaskWorkspace(
            task_id=safe_id,
            root=root,
            images_dir=root / "images",
            tool_outputs_dir=root / "tool_outputs",
            vector_store_dir=root / "vector_store",
            positive_reviews_path=root / "positive_reviews.jsonl",
            report_path=root / "report.md",
        )

    def create_workspace(self, task_id: str | None = None) -> TaskWorkspace:
        """Create and return an isolated workspace for a research task."""
        resolved_id = task_id or self.generate_task_id()
        workspace = self._build_workspace_paths(resolved_id)
        for directory in (
            workspace.root,
            workspace.images_dir,
            workspace.tool_outputs_dir,
            workspace.vector_store_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return workspace

    def get_workspace(self, task_id: str) -> TaskWorkspace:
        """Return an existing task workspace, raising FileNotFoundError if absent."""
        workspace = self._build_workspace_paths(task_id)
        if not workspace.root.exists():
            raise FileNotFoundError(f"Task workspace does not exist: {workspace.root}")
        return workspace

    def save_tool_output(
        self,
        task_id: str,
        call_id: str,
        content: str,
        truncate_chars: int,
    ) -> ToolOutputWriteResult:
        """Dump large tool output to disk and return a truncated preview for the LLM."""
        total_chars = len(content)
        if total_chars <= truncate_chars:
            return ToolOutputWriteResult(
                truncated=False,
                text=content,
                file_path=None,
                total_chars=total_chars,
            )

        workspace = self.get_workspace(task_id)
        safe_call_id = _validate_safe_identifier(call_id, label="call_id")
        target = workspace.tool_outputs_dir / f"{safe_call_id}.txt"
        suffix = 1
        while target.exists():
            target = workspace.tool_outputs_dir / f"{safe_call_id}_{suffix}.txt"
            suffix += 1

        target.write_text(content, encoding="utf-8")
        total_lines = content.count("\n") + 1
        preview = content[:truncate_chars]
        notice = (
            f"\n\n[Tool output truncated: {total_chars} chars, {total_lines} lines. "
            f"Full output saved to: {target}. "
            f"Use the file read tool with start_line/end_line to inspect the rest.]"
        )
        return ToolOutputWriteResult(
            truncated=True,
            text=preview + notice,
            file_path=target,
            total_chars=total_chars,
        )

    def read_file_lines(
        self,
        task_id: str,
        file_path: str | Path,
        start_line: int = 1,
        end_line: int = 200,
    ) -> str:
        """Read a 1-indexed inclusive line range from a file inside the task workspace."""
        if start_line < 1:
            raise ValueError("start_line must be >= 1")
        if end_line < start_line:
            raise ValueError("end_line must be >= start_line")

        workspace = self.get_workspace(task_id)
        candidate = Path(file_path)
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (workspace.root / candidate).resolve()
        )
        if not resolved.is_relative_to(workspace.root):
            raise PermissionError(
                f"Access denied: {resolved} is outside task workspace {workspace.root}"
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"File not found: {resolved}")

        lines = resolved.read_text(encoding="utf-8").splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return f"[{resolved.name}: empty file]"

        clamped_end = min(end_line, total_lines)
        if start_line > total_lines:
            return f"[{resolved.name}: start_line {start_line} exceeds total lines ({total_lines})]"

        selected = [
            f"{idx}: {lines[idx - 1]}"
            for idx in range(start_line, clamped_end + 1)
        ]
        header = f"[{resolved.name} lines {start_line}-{clamped_end} of {total_lines}]"
        return header + "\n" + "\n".join(selected)

    def append_positive_reviews(
        self,
        task_id: str,
        reviews: list[dict[str, Any]],
        max_limit: int | None = None,
    ) -> int:
        """Append text-only positive reviews to `positive_reviews.jsonl` up to `max_limit`."""
        workspace = self.get_workspace(task_id)
        existing_count = 0
        if workspace.positive_reviews_path.exists():
            with workspace.positive_reviews_path.open("r", encoding="utf-8") as fh:
                existing_count = sum(1 for line in fh if line.strip())

        if max_limit is not None and existing_count >= max_limit:
            return 0

        remaining = (
            len(reviews)
            if max_limit is None
            else max(0, max_limit - existing_count)
        )
        to_write = reviews[:remaining]
        if not to_write:
            return 0

        written = 0
        with workspace.positive_reviews_path.open("a", encoding="utf-8") as fh:
            for item in to_write:
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                record = {
                    "text": text,
                    "date": item.get("date"),
                    "sku": item.get("sku"),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
        return written

    def save_report(self, task_id: str, report_markdown: str) -> Path:
        """Write the final research report markdown file for the task."""
        workspace = self.get_workspace(task_id)
        workspace.report_path.write_text(report_markdown, encoding="utf-8")
        return workspace.report_path
