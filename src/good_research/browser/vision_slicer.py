"""Long-image downloading, vertical slicing, and batched Vision LLM analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from PIL import Image

from good_research.agent.llm import build_vision_message_content
from good_research.agent.memory import extract_text_from_message


def slice_tall_image(
    image_path: Path,
    output_dir: Path,
    *,
    max_height_px: int = 2000,
    prefix: str | None = None,
) -> list[Path]:
    """Slice a tall image vertically into strips <= `max_height_px` tall."""
    if max_height_px < 100:
        raise ValueError("max_height_px must be >= 100")

    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"Source image not found: {source}")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = prefix or source.stem
    slices: list[Path] = []

    with Image.open(source) as img:
        width, height = img.size
        if height <= max_height_px:
            target = output_dir / f"{stem}_slice_01.png"
            img.save(target, format="PNG")
            return [target]

        top = 0
        part_idx = 1
        while top < height:
            bottom = min(height, top + max_height_px)
            crop = img.crop((0, top, width, bottom))
            target = output_dir / f"{stem}_slice_{part_idx:02d}.png"
            crop.save(target, format="PNG")
            slices.append(target)
            top = bottom
            part_idx += 1

    return slices


def download_images_with_httpx(
    urls: Sequence[str],
    output_dir: Path,
    *,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 20.0,
    client: httpx.Client | None = None,
) -> list[Path]:
    """Download public product detail images via httpx into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def _fetch_all(http_client: httpx.Client) -> None:
        for idx, url in enumerate(urls, start=1):
            resp = http_client.get(url, headers=headers, follow_redirects=True)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            ext = ".jpg" if "jpeg" in ctype or "jpg" in ctype else ".webp" if "webp" in ctype else ".png"
            target = output_dir / f"detail_raw_{idx:02d}{ext}"
            target.write_bytes(resp.content)
            saved.append(target)

    if client is not None:
        _fetch_all(client)
    else:
        with httpx.Client(timeout=timeout_seconds) as new_client:
            _fetch_all(new_client)

    return saved


def analyze_images_with_vision(
    chat_model: BaseChatModel,
    image_paths: Sequence[Path],
    prompt_text: str,
    *,
    batch_size: int = 4,
) -> str:
    """Analyze image slices in batches with a Vision-capable chat model and return text summary."""
    if not image_paths:
        return "没有可供识别的图片切片。"
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    batch_summaries: list[str] = []
    total = len(image_paths)
    for start in range(0, total, batch_size):
        batch = list(image_paths[start : start + batch_size])
        batch_prompt = (
            f"{prompt_text}\n\n"
            f"（当前为第 {start + 1} 到第 {start + len(batch)} 张切片，共 {total} 张。"
            f"请精准提取商品规格参数、材质成分、认证标识、注意事项与宣传卖点，保持客观简洁。）"
        )
        content = build_vision_message_content(batch_prompt, batch)
        reply = chat_model.invoke([HumanMessage(content=content)])
        batch_summaries.append(extract_text_from_message(reply))

    return "\n\n---\n\n".join(batch_summaries)
