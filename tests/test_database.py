"""Unit tests for SQLite task and conversation turn storage."""

from __future__ import annotations

from pathlib import Path

from good_research.storage.database import SQLiteStorage


def test_task_crud_lifecycle(tmp_path: Path) -> None:
    db = SQLiteStorage(tmp_path / "data" / "good_research.db")
    db.initialize()
    db.initialize()  # idempotent

    created = db.create_task(
        task_id="task_1",
        thread_id="thread_1",
        product_url="https://item.jd.com/123456.html",
        workspace_dir=tmp_path / "agent_space" / "task_1",
        platform="jd",
    )
    assert created.status == "pending"
    assert created.platform == "jd"

    updated = db.update_task(
        "task_1",
        status="completed",
        report_path=tmp_path / "agent_space" / "task_1" / "report.md",
    )
    assert updated.status == "completed"
    assert updated.report_path is not None

    fetched = db.get_task("task_1")
    assert fetched is not None
    assert fetched.status == "completed"

    tasks = db.list_tasks()
    assert len(tasks) == 1
    assert tasks[0].task_id == "task_1"


def test_turn_storage_and_older_than_20_turns_query(tmp_path: Path) -> None:
    db = SQLiteStorage(tmp_path / "good_research.db")
    db.initialize()

    thread_id = "thread_long"
    for i in range(1, 26):
        db.save_turn(
            thread_id=thread_id,
            turn_number=i,
            user_input=f"第{i}轮用户输入",
            messages_json=f'[{{"role": "user", "content": "第{i}轮用户输入"}}]',
        )

    assert db.get_latest_turn_number(thread_id) == 25

    turn_3 = db.get_turn(thread_id, 3)
    assert turn_3 is not None
    assert turn_3.user_input == "第3轮用户输入"

    older_at_20 = db.get_older_user_inputs(thread_id, current_turn_number=20, recent_window=20)
    assert older_at_20 == []

    older_at_25 = db.get_older_user_inputs(thread_id, current_turn_number=25, recent_window=20)
    assert [(item.turn_number, item.user_input) for item in older_at_25] == [
        (1, "第1轮用户输入"),
        (2, "第2轮用户输入"),
        (3, "第3轮用户输入"),
        (4, "第4轮用户输入"),
        (5, "第5轮用户输入"),
    ]


def test_task_event_append_and_replay_order(tmp_path: Path) -> None:
    db = SQLiteStorage(tmp_path / "good_research.db")
    db.initialize()

    db.append_task_event("task_9", 0, {"type": "user_message", "text": "调研商品：https://item.jd.com/1.html"})
    db.append_task_event(
        "task_9",
        1,
        {
            "type": "tool_call",
            "tools": [{"name": "browser_open_url", "args": {"url": "https://item.jd.com/1.html"}}],
            "thinking": "先打开商品页",
            "usage": {"input_tokens": 3521, "output_tokens": 96, "total_tokens": 3617},
        },
    )
    db.append_task_event("task_9", 2, {"type": "completed", "reply": "完成"})
    # 同 offset 重写不产生重复行
    db.append_task_event("task_9", 2, {"type": "completed", "reply": "完成（更新）"})

    items = db.list_task_events("task_9")
    assert [item["offset"] for item in items] == [0, 1, 2]
    assert items[0]["event"]["type"] == "user_message"
    # 思考过程、工具调用参数、token 消耗完整保留
    tool_event = items[1]["event"]
    assert tool_event["thinking"] == "先打开商品页"
    assert tool_event["tools"][0]["name"] == "browser_open_url"
    assert tool_event["usage"]["total_tokens"] == 3617
    assert items[2]["event"]["reply"] == "完成（更新）"
    assert db.list_task_events("task_missing") == []
