"""LLM, Embedding, and Vision multimodal adapters for OpenAI and Anthropic formats."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Sequence

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from good_research.config import EnvSettings

_MIME_BY_SUFFIX: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def create_chat_model(
    env: EnvSettings,
    *,
    temperature: float = 0.2,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """Create a chat model supporting OpenAI or Anthropic format from `.env` settings."""
    if env.llm_provider == "openai":
        kwargs: dict[str, Any] = {
            "model": env.llm_model,
            "openai_api_key": env.llm_api_key,
            "openai_api_base": env.llm_base_url,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return ChatOpenAI(**kwargs)

    if env.llm_provider == "anthropic":
        return ChatAnthropic(
            model=env.llm_model,
            anthropic_api_key=env.llm_api_key,
            anthropic_api_url=env.llm_base_url,
            temperature=temperature,
            max_tokens=max_tokens or 4096,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {env.llm_provider!r}")


def create_embeddings(env: EnvSettings) -> OpenAIEmbeddings:
    """Create an OpenAI-compatible Embedding client from `.env` settings."""
    return OpenAIEmbeddings(
        model=env.embedding_model,
        openai_api_key=env.embedding_api_key,
        openai_api_base=env.embedding_base_url,
        # 第三方 OpenAI 兼容端点只接受字符串数组；默认路径会用 tiktoken
        # 分词后传 token id 数组，导致 400: input must be an array of strings。
        check_embedding_ctx_length=False,
    )


def build_vision_message_content(
    prompt_text: str,
    image_paths: Sequence[Path],
) -> list[dict[str, Any]]:
    """Build LangChain multimodal content blocks (text + base64 images) for Vision models."""
    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for image_path in image_paths:
        resolved = Path(image_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Image file not found: {resolved}")
        suffix = resolved.suffix.lower()
        mime_type = _MIME_BY_SUFFIX.get(suffix, "image/png")
        encoded = base64.b64encode(resolved.read_bytes()).decode("ascii")
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
            }
        )
    return blocks
