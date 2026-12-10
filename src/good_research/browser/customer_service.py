"""AI-first customer service chat flow with configurable escalation to human support."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

from good_research.browser.session import BrowserManager

_AI_UNCERTAINTY_PHRASES = (
    "不知道",
    "不太清楚",
    "不清楚",
    "无法解答",
    "无法回答",
    "暂不支持",
    "没有查询到",
    "没太明白",
    "抱歉",
    "建议咨询人工",
    "转人工",
)


def is_ai_unable_to_answer(reply_text: str) -> bool:
    """Heuristic check for whether an AI customer service reply failed to answer."""
    cleaned = reply_text.strip()
    if not cleaned:
        return True
    return any(phrase in cleaned for phrase in _AI_UNCERTAINTY_PHRASES)


class CustomerServiceTransport(Protocol):
    """Abstract chat transport so Playwright and offline tests share identical logic."""

    def send_message(self, text: str) -> None:
        """Send a chat message."""

    def fetch_messages(self) -> list[str]:
        """Return ordered chat messages currently visible in the conversation."""


class PlaywrightChatTransport:
    """Playwright DOM transport for e-commerce customer service chat boxes."""

    def __init__(
        self,
        browser: BrowserManager,
        *,
        input_selector: str,
        message_selector: str,
        send_button_selector: str | None = None,
    ) -> None:
        self.browser = browser
        self.input_selector = input_selector
        self.message_selector = message_selector
        self.send_button_selector = send_button_selector

    def send_message(self, text: str) -> None:
        if self.send_button_selector:
            self.browser.fill(self.input_selector, text, press_enter=False)
            self.browser.click(self.send_button_selector)
        else:
            self.browser.fill(self.input_selector, text, press_enter=True)

    def fetch_messages(self) -> list[str]:
        return self.browser.read_selector_texts(self.message_selector, limit=50)


@dataclass(frozen=True, slots=True)
class CustomerServiceResult:
    """Outcome of the customer service inquiry flow."""

    mode: Literal["ai", "human", "human_timeout"]
    answered: bool
    ai_replies: list[str]
    human_replies: list[str]
    escalated_to_human: bool
    note: str


def _wait_for_new_replies(
    transport: CustomerServiceTransport,
    *,
    baseline_count: int,
    timeout_seconds: float,
    poll_interval_seconds: float,
    sleep_fn: Callable[[float], None],
    monotonic_fn: Callable[[], float],
) -> list[str]:
    deadline = monotonic_fn() + timeout_seconds
    while True:
        messages = transport.fetch_messages()
        if len(messages) > baseline_count:
            return messages[baseline_count:]
        if monotonic_fn() >= deadline:
            return []
        sleep_fn(poll_interval_seconds)


def run_customer_service_flow(
    transport: CustomerServiceTransport,
    question: str,
    *,
    ai_timeout_seconds: float = 10.0,
    human_trigger_text: str = "转人工",
    human_timeout_seconds: float = 30.0,
    poll_interval_seconds: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    ai_unable_fn: Callable[[str], bool] = is_ai_unable_to_answer,
) -> CustomerServiceResult:
    """Execute the configured AI -> human escalation chat flow.

    1. Send `question` and wait up to `ai_timeout_seconds` for AI reply.
    2. Escalate with `human_trigger_text` only if AI timed out OR replied it doesn't know.
    3. After escalation, wait up to `human_timeout_seconds` for a human reply.
    """
    initial_count = len(transport.fetch_messages())
    transport.send_message(question)
    # Count after sending in case the user's own outgoing bubble appears in fetch_messages.
    after_send_messages = transport.fetch_messages()
    baseline = max(initial_count, len(after_send_messages))

    ai_replies = _wait_for_new_replies(
        transport,
        baseline_count=baseline,
        timeout_seconds=ai_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
    )

    need_human = not ai_replies or all(ai_unable_fn(reply) for reply in ai_replies)
    if not need_human:
        return CustomerServiceResult(
            mode="ai",
            answered=True,
            ai_replies=ai_replies,
            human_replies=[],
            escalated_to_human=False,
            note="AI 客服已直接解答问题。",
        )

    escalation_reason = (
        f"AI 客服在 {ai_timeout_seconds}s 内未回应"
        if not ai_replies
        else "AI 客服未能实质回答（回应不知道/无法解答）"
    )

    pre_trigger_count = len(transport.fetch_messages())
    transport.send_message(human_trigger_text)
    after_trigger = transport.fetch_messages()
    human_baseline = max(pre_trigger_count, len(after_trigger))

    human_replies = _wait_for_new_replies(
        transport,
        baseline_count=human_baseline,
        timeout_seconds=human_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
    )

    if human_replies:
        return CustomerServiceResult(
            mode="human",
            answered=True,
            ai_replies=ai_replies,
            human_replies=human_replies,
            escalated_to_human=True,
            note=f"{escalation_reason}，已输入“{human_trigger_text}”并获得人工客服回复。",
        )

    return CustomerServiceResult(
        mode="human_timeout",
        answered=False,
        ai_replies=ai_replies,
        human_replies=[],
        escalated_to_human=True,
        note=f"{escalation_reason}，已输入“{human_trigger_text}”，但人工客服在 {human_timeout_seconds}s 内未回应。",
    )
