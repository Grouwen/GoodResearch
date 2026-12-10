"""Unit tests for task-isolated workspace management."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from good_research.storage.workspace import TaskWorkspaceManager


def test_create_workspace_and_reject_traversal(tmp_path: Path) -> None:
    manager = TaskWorkspaceManager(tmp_path / "agent_space")
    ws = manager.create_workspace("task_demo_01")

    assert ws.root.is_dir()
    assert ws.images_dir.is_dir()
    assert ws.tool_outputs_dir.is_dir()
    assert ws.vector_store_dir.is_dir()

    with pytest.raises(ValueError):
        manager.create_workspace("../escape")

    with pytest.raises(ValueError):
        manager.create_workspace("bad/slash")


def test_save_tool_output_inline_and_truncated(tmp_path: Path) -> None:
    manager = TaskWorkspaceManager(tmp_path / "agent_space")
    ws = manager.create_workspace("task_01")

    small = manager.save_tool_output("task_01", "call_1", "short text", truncate_chars=50)
    assert small.truncated is False
    assert small.file_path is None
    assert small.text == "short text"

    long_content = "\n".join(f"line_{i}" for i in range(1, 101))
    large = manager.save_tool_output("task_01", "call_2", long_content, truncate_chars=40)
    assert large.truncated is True
    assert large.file_path is not None
    assert large.file_path.is_file()
    assert large.file_path.parent == ws.tool_outputs_dir
    assert "Tool output truncated" in large.text

    chunk = manager.read_file_lines("task_01", large.file_path, start_line=10, end_line=12)
    assert "10: line_10" in chunk
    assert "12: line_12" in chunk

    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(PermissionError):
        manager.read_file_lines("task_01", outside, start_line=1, end_line=5)


def test_append_positive_reviews_respects_limit_and_text_only(tmp_path: Path) -> None:
    manager = TaskWorkspaceManager(tmp_path / "agent_space")
    ws = manager.create_workspace("task_reviews")

    batch1 = [
        {"text": "质量不错", "date": "2026-10-01", "sku": "黑色", "images": ["ignore.jpg"]},
        {"text": "   ", "date": "2026-10-02"},
        {"text": "物流很快", "date": "2026-10-03", "sku": "白色"},
    ]
    written1 = manager.append_positive_reviews("task_reviews", batch1, max_limit=3)
    assert written1 == 2

    batch2 = [
        {"text": "性价比高"},
        {"text": "超出预期"},
    ]
    written2 = manager.append_positive_reviews("task_reviews", batch2, max_limit=3)
    assert written2 == 1

    lines = ws.positive_reviews_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert set(first.keys()) == {"text", "date", "sku"}
    assert "images" not in first


def test_save_report(tmp_path: Path) -> None:
    manager = TaskWorkspaceManager(tmp_path / "agent_space")
    manager.create_workspace("task_rpt")
    report_path = manager.save_report("task_rpt", "# 调研报告\n\n结论")
    assert report_path.is_file()
    assert report_path.read_text(encoding="utf-8").startswith("# 调研报告")
