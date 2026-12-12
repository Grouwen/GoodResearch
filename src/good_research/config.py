"""Configuration management for GoodResearch (.env and user_config.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    """Sensitive credentials and endpoint settings loaded from `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_base_url: str = Field(..., min_length=1)
    llm_api_key: str = Field(..., min_length=1)
    llm_model: str = Field(..., min_length=1)

    embedding_base_url: str = Field(..., min_length=1)
    embedding_api_key: str = Field(..., min_length=1)
    embedding_model: str = Field(..., min_length=1)

    tavily_api_key: str = Field(..., min_length=1)

    @field_validator("llm_base_url", "embedding_base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")


class BrowserConfig(BaseModel):
    """Playwright browser behavior settings.

    `mode` 为 `"launch"` 时由 Playwright 启动持久化浏览器（方案 B）；
    为 `"cdp"` 时通过 `cdp_endpoint` 附加到用户已启动的真实 Chrome（方案 A）。
    """

    mode: Literal["launch", "cdp"] = "launch"
    headless: bool = False
    profile_dir: str = "browser_profile"
    executable_path: str | None = None
    channel: str | None = None
    cdp_endpoint: str = "http://127.0.0.1:9222"
    # cdp 模式下端口未就绪时是否自动拉起带调试端口的真实 Chrome
    cdp_auto_launch: bool = True
    # 服务退出时是否同步关闭"自动拉起"的浏览器（手动启动的浏览器不受影响）
    close_on_exit: bool = True

    @field_validator("executable_path", "channel")
    @classmethod
    def _empty_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("cdp_endpoint")
    @classmethod
    def _strip_endpoint(cls, value: str) -> str:
        return value.strip().rstrip("/")


class CustomerServiceConfig(BaseModel):
    """Customer service chat escalation and timeout settings."""

    ai_timeout_seconds: int = Field(default=10, ge=1)
    human_trigger_text: str = Field(default="转人工", min_length=1)
    human_timeout_seconds: int = Field(default=30, ge=1)


class ReviewsConfig(BaseModel):
    """Product review collection limits."""

    max_positive_reviews_dump: int = Field(default=500, ge=0)


class ContextConfig(BaseModel):
    """Conversation turn window and tool output truncation limits."""

    max_recent_turns: int = Field(default=20, ge=1)
    tool_output_truncate_chars: int = Field(default=4000, ge=200)


class VisionConfig(BaseModel):
    """Long-image slicing and multimodal batching settings."""

    slice_max_height_px: int = Field(default=2000, ge=200)
    slices_per_batch: int = Field(default=4, ge=1)


class UserConfig(BaseModel):
    """Non-sensitive runtime configuration loaded from `user_config.json`."""

    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    customer_service: CustomerServiceConfig = Field(default_factory=CustomerServiceConfig)
    reviews: ReviewsConfig = Field(default_factory=ReviewsConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)


class AppConfig(BaseModel):
    """Resolved application configuration combining `.env`, `user_config.json`, and paths."""

    project_root: Path
    env: EnvSettings
    user: UserConfig

    @property
    def browser_profile_dir(self) -> Path:
        return self._resolve_path(self.user.browser.profile_dir)

    @property
    def browser_executable_path(self) -> Path | None:
        raw = self.user.browser.executable_path
        return self._resolve_path(raw) if raw else None

    @property
    def agent_space_dir(self) -> Path:
        return self.project_root / "agent_space"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "good_research.db"

    @property
    def memory_dir(self) -> Path:
        return self.project_root / "memory"

    @property
    def experiences_dir(self) -> Path:
        return self.project_root / "experiences"

    @property
    def skills_dir(self) -> Path:
        return self.project_root / "skills"

    @property
    def agent_md_path(self) -> Path:
        return self.project_root / "src" / "good_research" / "agent" / "Agent.md"

    def _resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else (self.project_root / path)

    def ensure_runtime_dirs(self) -> None:
        """Create required local runtime directories if they do not exist."""
        for directory in (
            self.browser_profile_dir,
            self.agent_space_dir,
            self.data_dir,
            self.memory_dir,
            self.experiences_dir,
            self.skills_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_user_config(config_path: Path | None = None) -> UserConfig:
    """Load `user_config.json` if present, otherwise return default UserConfig."""
    if config_path is None or not config_path.exists():
        return UserConfig()
    raw_text = config_path.read_text(encoding="utf-8")
    data = json.loads(raw_text) if raw_text.strip() else {}
    return UserConfig.model_validate(data)


def load_app_config(
    project_root: Path | None = None,
    env_file: Path | None = None,
    user_config_file: Path | None = None,
) -> AppConfig:
    """Load and validate full application configuration."""
    root = (project_root or Path.cwd()).resolve()
    resolved_env_file = env_file or (root / ".env")
    resolved_user_config = user_config_file or (root / "user_config.json")

    if resolved_env_file.exists():
        load_dotenv(dotenv_path=resolved_env_file, override=False)

    env_settings = EnvSettings(_env_file=resolved_env_file if resolved_env_file.exists() else None)
    user_config = load_user_config(resolved_user_config)
    return AppConfig(project_root=root, env=env_settings, user=user_config)
