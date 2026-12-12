"""Unit tests for configuration loading and runtime directory initialization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from good_research.config import load_app_config, load_user_config


def test_load_user_config_defaults_when_missing(tmp_path: Path) -> None:
    cfg = load_user_config(tmp_path / "missing.json")
    assert cfg.browser.mode == "launch"
    assert cfg.browser.cdp_endpoint == "http://127.0.0.1:9222"
    assert cfg.browser.cdp_auto_launch is True
    assert cfg.browser.close_on_exit is True
    assert cfg.browser.headless is False
    assert cfg.customer_service.ai_timeout_seconds == 10
    assert cfg.customer_service.human_trigger_text == "转人工"
    assert cfg.customer_service.human_timeout_seconds == 30
    assert cfg.reviews.max_positive_reviews_dump == 500
    assert cfg.context.max_recent_turns == 20
    assert cfg.context.tool_output_truncate_chars == 4000


def test_load_app_config_reads_env_and_user_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "LLM_PROVIDER",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_API_KEY",
        "EMBEDDING_MODEL",
        "TAVILY_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LLM_PROVIDER=anthropic",
                "LLM_BASE_URL=https://api.anthropic.com/",
                "LLM_API_KEY=test-llm-key",
                "LLM_MODEL=claude-sonnet-4-20250514",
                "EMBEDDING_BASE_URL=https://api.openai.com/v1/",
                "EMBEDDING_API_KEY=test-emb-key",
                "EMBEDDING_MODEL=text-embedding-3-small",
                "TAVILY_API_KEY=test-tavily-key",
            ]
        ),
        encoding="utf-8",
    )

    user_cfg_file = tmp_path / "user_config.json"
    user_cfg_file.write_text(
        json.dumps(
            {
                "browser": {
                    "mode": "cdp",
                    "cdp_endpoint": "http://127.0.0.1:9222/",
                    "cdp_auto_launch": False,
                    "close_on_exit": False,
                    "headless": True,
                    "profile_dir": "custom_profile",
                    "executable_path": "browsers/chrome.exe",
                    "channel": "  ",
                },
                "customer_service": {"ai_timeout_seconds": 15},
                "reviews": {"max_positive_reviews_dump": 200},
                "context": {"max_recent_turns": 20, "tool_output_truncate_chars": 2500},
            }
        ),
        encoding="utf-8",
    )

    app_cfg = load_app_config(
        project_root=tmp_path,
        env_file=env_file,
        user_config_file=user_cfg_file,
    )

    assert app_cfg.env.llm_provider == "anthropic"
    assert app_cfg.env.llm_base_url == "https://api.anthropic.com"
    assert app_cfg.env.embedding_base_url == "https://api.openai.com/v1"
    assert app_cfg.user.browser.mode == "cdp"
    assert app_cfg.user.browser.cdp_endpoint == "http://127.0.0.1:9222"  # 尾部斜杠已去除
    assert app_cfg.user.browser.cdp_auto_launch is False
    assert app_cfg.user.browser.close_on_exit is False
    assert app_cfg.user.browser.headless is True
    assert app_cfg.user.browser.channel is None
    assert app_cfg.browser_executable_path == (tmp_path / "browsers" / "chrome.exe")
    assert app_cfg.user.customer_service.ai_timeout_seconds == 15
    assert app_cfg.user.reviews.max_positive_reviews_dump == 200
    assert app_cfg.user.context.tool_output_truncate_chars == 2500
    assert app_cfg.browser_profile_dir == (tmp_path / "custom_profile")

    app_cfg.ensure_runtime_dirs()
    for expected in (
        app_cfg.browser_profile_dir,
        app_cfg.agent_space_dir,
        app_cfg.data_dir,
        app_cfg.memory_dir,
        app_cfg.experiences_dir,
        app_cfg.skills_dir,
    ):
        assert expected.is_dir()


def test_invalid_provider_raises_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "invalid-provider")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "k1")
    monkeypatch.setenv("LLM_MODEL", "m1")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "k2")
    monkeypatch.setenv("EMBEDDING_MODEL", "e1")
    monkeypatch.setenv("TAVILY_API_KEY", "t1")

    with pytest.raises(ValidationError):
        load_app_config(project_root=tmp_path)


def test_agent_md_exists_in_agent_package() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    agent_md = repo_root / "src" / "good_research" / "agent" / "Agent.md"
    assert agent_md.is_file()
    content = agent_md.read_text(encoding="utf-8")
    assert "严禁" in content
    assert "browser_profile" in content
    assert "转人工" in content
