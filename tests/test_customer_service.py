"""Unit tests for AI-first customer service escalation state machine."""

from __future__ import annotations

from good_research.browser.customer_service import (
    is_ai_unable_to_answer,
    run_customer_service_flow,
)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _FakeTransport:
    def __init__(self, script_on_send: dict[str, tuple[float, str]] | None = None) -> None:
        self.clock = _FakeClock()
        self.messages: list[str] = []
        self.sent: list[str] = []
        self._script = script_on_send or {}
        self._pending_replies: list[tuple[float, str]] = []

    def send_message(self, text: str) -> None:
        self.sent.append(text)
        self.messages.append(f"user: {text}")
        for key, (delay, reply) in self._script.items():
            if key in text:
                self._pending_replies.append((self.clock.now + delay, reply))
                break

    def fetch_messages(self) -> list[str]:
        still_pending: list[tuple[float, str]] = []
        for ready_at, reply in self._pending_replies:
            if self.clock.now >= ready_at:
                self.messages.append(reply)
            else:
                still_pending.append((ready_at, reply))
        self._pending_replies = still_pending
        return list(self.messages)


def test_ai_answers_directly_without_human_escalation() -> None:
    transport = _FakeTransport(
        script_on_send={"保修": (1.0, "这款支持官方两年质保，非人为损坏免费换新。")}
    )
    res = run_customer_service_flow(
        transport,
        "请问这款保修几年？",
        ai_timeout_seconds=10.0,
        human_timeout_seconds=30.0,
        sleep_fn=transport.clock.sleep,
        monotonic_fn=transport.clock.monotonic,
    )
    assert res.mode == "ai"
    assert res.answered is True
    assert res.escalated_to_human is False
    assert "转人工" not in transport.sent


def test_ai_timeout_triggers_human_and_succeeds() -> None:
    transport = _FakeTransport(
        script_on_send={
            "转人工": (4.0, "您好，人工客服为您服务，内胆材质为 316L 不锈钢。"),
        }
    )
    res = run_customer_service_flow(
        transport,
        "内胆是什么材质？",
        ai_timeout_seconds=10.0,
        human_trigger_text="转人工",
        human_timeout_seconds=30.0,
        sleep_fn=transport.clock.sleep,
        monotonic_fn=transport.clock.monotonic,
    )
    assert res.mode == "human"
    assert res.answered is True
    assert res.escalated_to_human is True
    assert transport.sent == ["内胆是什么材质？", "转人工"]
    assert "316L" in res.human_replies[0]


def test_ai_unknown_reply_triggers_human() -> None:
    assert is_ai_unable_to_answer("抱歉，这个问题我不知道，建议您查看详情页。") is True
    transport = _FakeTransport(
        script_on_send={
            "是否": (1.0, "不好意思，这个问题我不知道呢。"),
            "转人工": (3.0, "人工回复：支持 7 天无理由退货。"),
        }
    )
    res = run_customer_service_flow(
        transport,
        "是否支持拆封退货？",
        ai_timeout_seconds=10.0,
        human_timeout_seconds=30.0,
        sleep_fn=transport.clock.sleep,
        monotonic_fn=transport.clock.monotonic,
    )
    assert res.mode == "human"
    assert res.answered is True
    assert res.escalated_to_human is True


def test_human_timeout_returns_non_blocking_timeout_result() -> None:
    transport = _FakeTransport(script_on_send={})
    res = run_customer_service_flow(
        transport,
        "电池循环次数是多少？",
        ai_timeout_seconds=10.0,
        human_timeout_seconds=30.0,
        sleep_fn=transport.clock.sleep,
        monotonic_fn=transport.clock.monotonic,
    )
    assert res.mode == "human_timeout"
    assert res.answered is False
    assert res.escalated_to_human is True
    assert "30.0s" in res.note
