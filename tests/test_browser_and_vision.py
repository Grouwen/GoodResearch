"""Unit tests for platform detection, httpx image download, Pillow slicing, and Vision batching."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from PIL import Image

from good_research.browser.session import detect_platform
from good_research.browser.vision_slicer import (
    analyze_images_with_vision,
    download_images_with_httpx,
    slice_tall_image,
)


class _FakeVisionModel(BaseChatModel):
    seen_image_counts: list[int] = []

    @property
    def _llm_type(self) -> str:
        return "fake-vision"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        content = messages[0].content
        assert isinstance(content, list)
        img_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "image_url"]
        self.seen_image_counts.append(len(img_blocks))
        idx = len(self.seen_image_counts)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=f"批次{idx}识别参数: 功率 1200W"))]
        )


def test_detect_platform_urls() -> None:
    assert detect_platform("https://item.taobao.com/item.htm?id=123") == "taobao"
    assert detect_platform("https://detail.tmall.com/item.htm?id=456") == "tmall"
    assert detect_platform("https://item.jd.com/10001.html") == "jd"
    assert detect_platform("https://3.cn/123abc") == "jd"
    assert detect_platform("https://mobile.yangkeduo.com/goods.html") == "pinduoduo"
    assert detect_platform("https://detail.1688.com/offer/123.html") == "1688"
    assert detect_platform("https://www.xiaohongshu.com/explore/abc") == "xiaohongshu"


def test_slice_tall_image_and_analyze_with_vision(tmp_path: Path) -> None:
    tall_path = tmp_path / "detail_long.png"
    Image.new("RGB", (800, 4500), color=(20, 120, 200)).save(tall_path)

    slices_dir = tmp_path / "images"
    slices = slice_tall_image(tall_path, slices_dir, max_height_px=2000, prefix="item")
    assert len(slices) == 3

    heights = []
    for p in slices:
        with Image.open(p) as im:
            heights.append(im.size[1])
    assert heights == [2000, 2000, 500]

    vision_llm = _FakeVisionModel()
    summary = analyze_images_with_vision(
        vision_llm,
        slices,
        "提取参数",
        batch_size=2,
    )
    assert vision_llm.seen_image_counts == [2, 1]
    assert "批次1识别参数" in summary
    assert "批次2识别参数" in summary


def test_download_images_with_httpx_mock_transport(tmp_path: Path) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (50, 50), color=(10, 200, 30)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=png_bytes, headers={"content-type": "image/png"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    saved = download_images_with_httpx(
        ["https://cdn.example.com/a.png", "https://cdn.example.com/b.png"],
        tmp_path / "dl",
        client=client,
    )
    assert len(saved) == 2
    assert all(p.is_file() and p.suffix == ".png" for p in saved)


def test_browser_manager_passes_executable_path_and_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from good_research.browser.session import BrowserManager

    captured_calls: list[dict[str, Any]] = []

    class _FakePage:
        url = "https://example.com"
        def is_closed(self) -> bool: return False
        def on(self, *args: Any) -> None: pass
        def goto(self, *args: Any, **kwargs: Any) -> None: pass
        def wait_for_timeout(self, *args: Any) -> None: pass
        def title(self) -> str: return "ok"
        def locator(self, *args: Any) -> Any:
            class _Loc:
                def count(self) -> int: return 0
            return _Loc()

    class _FakeContext:
        pages = [_FakePage()]
        def close(self) -> None: pass

    class _FakeChromium:
        def launch_persistent_context(self, **kwargs: Any) -> _FakeContext:
            captured_calls.append(kwargs)
            return _FakeContext()

    class _FakePlaywright:
        chromium = _FakeChromium()
        def stop(self) -> None: pass

    class _FakeSyncPlaywrightCM:
        def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("good_research.browser.session.sync_playwright", lambda: _FakeSyncPlaywrightCM())

    exe = tmp_path / "chrome.exe"
    exe.write_bytes(b"exe")
    mgr = BrowserManager(tmp_path / "profile", headless=True, executable_path=exe)
    try:
        mgr.open_url("https://example.com")
    finally:
        mgr.close()

    assert captured_calls[0]["executable_path"] == str(exe.resolve())
    assert "channel" not in captured_calls[0]
    # 去自动化痕迹的启动参数
    assert captured_calls[0]["ignore_default_args"] == ["--enable-automation"]
    assert captured_calls[0]["args"] == ["--disable-blink-features=AutomationControlled"]

    mgr_bad = BrowserManager(tmp_path / "profile2", executable_path=tmp_path / "missing.exe")
    try:
        with pytest.raises(FileNotFoundError):
            mgr_bad.open_url("https://example.com")
    finally:
        mgr_bad.close()

    mgr_chan = BrowserManager(tmp_path / "profile3", channel="msedge")
    try:
        mgr_chan.open_url("https://example.com")
    finally:
        mgr_chan.close()
    assert captured_calls[1]["channel"] == "msedge"

    # warm_up 在未导航时就会启动浏览器
    mgr_warm = BrowserManager(tmp_path / "profile4")
    try:
        mgr_warm.warm_up()
    finally:
        mgr_warm.close()
    assert len(captured_calls) == 3
    assert captured_calls[2]["user_data_dir"] == str((tmp_path / "profile4").resolve())
    assert captured_calls[2]["ignore_default_args"] == ["--enable-automation"]
