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


def test_browser_manager_cdp_attaches_and_disconnects_without_closing_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from good_research.browser.session import BrowserManager

    events: list[str] = []
    captured_endpoints: list[str] = []

    class _FakeCdpPage:
        def __init__(self) -> None:
            self._closed = False
            self.url = "https://example.com"

        def is_closed(self) -> bool:
            return self._closed

        def on(self, *args: Any) -> None:
            events.append("page.on")

        def goto(self, url: str, *args: Any, **kwargs: Any) -> None:
            self.url = url

        def wait_for_timeout(self, *args: Any) -> None:
            pass

        def title(self) -> str:
            return "cdp-title"

        def locator(self, *args: Any) -> Any:
            class _Loc:
                def count(self) -> int:
                    return 0

            return _Loc()

        def close(self) -> None:
            self._closed = True
            events.append("page.close")

    class _FakeCdpContext:
        def __init__(self) -> None:
            self.pages: list[Any] = []
            self.new_page_calls = 0

        def new_page(self) -> _FakeCdpPage:
            self.new_page_calls += 1
            return _FakeCdpPage()

        def close(self) -> None:
            events.append("context.close")

    cdp_context = _FakeCdpContext()

    class _FakeCdpBrowser:
        contexts = [cdp_context]

        def is_connected(self) -> bool:
            return True

        def close(self) -> None:
            events.append("browser.close")

        def new_context(self) -> _FakeCdpContext:
            return _FakeCdpContext()

    class _FakeChromium:
        def connect_over_cdp(self, endpoint_url: str, **kwargs: Any) -> _FakeCdpBrowser:
            captured_endpoints.append(endpoint_url)
            return _FakeCdpBrowser()

        def launch_persistent_context(self, **kwargs: Any) -> Any:
            events.append("launch_persistent_context")
            raise AssertionError("cdp mode must not launch its own browser")

    class _FakePlaywright:
        chromium = _FakeChromium()

        def stop(self) -> None:
            events.append("playwright.stop")

    class _FakeSyncPlaywrightCM:
        def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("good_research.browser.session.sync_playwright", lambda: _FakeSyncPlaywrightCM())

    mgr = BrowserManager(tmp_path / "profile", cdp_endpoint="http://127.0.0.1:9222")
    try:
        mgr.warm_up()
        snapshot = mgr.open_url("https://item.jd.com/1.html")
    finally:
        mgr.close()

    assert captured_endpoints == ["http://127.0.0.1:9222"]
    assert snapshot.title == "cdp-title"
    assert snapshot.platform == "jd"
    # 附加模式新开专属标签页，不接管已有页面，也不自行启动浏览器
    assert cdp_context.new_page_calls == 1
    assert "launch_persistent_context" not in events
    # 断开时只关自己的标签页并断开连接，绝不能关闭用户浏览器（默认 context）
    assert "page.close" in events
    assert "browser.close" in events
    assert "context.close" not in events
    assert "playwright.stop" in events


def test_browser_manager_cdp_auto_launches_on_connect_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from good_research.browser.session import BrowserManager

    spawned: list[list[str]] = []
    connect_attempts: list[str] = []

    class _FakeCdpPage:
        def __init__(self) -> None:
            self._closed = False
            self.url = "about:blank"

        def is_closed(self) -> bool:
            return self._closed

        def on(self, *args: Any) -> None:
            pass

        def goto(self, url: str, *args: Any, **kwargs: Any) -> None:
            self.url = url

        def wait_for_timeout(self, *args: Any) -> None:
            pass

        def title(self) -> str:
            return "auto-launched"

        def locator(self, *args: Any) -> Any:
            class _Loc:
                def count(self) -> int:
                    return 0

            return _Loc()

        def close(self) -> None:
            self._closed = True

    class _FakeCdpContext:
        def __init__(self) -> None:
            self.pages: list[Any] = []
            self.new_page_calls = 0

        def new_page(self) -> _FakeCdpPage:
            self.new_page_calls += 1
            return _FakeCdpPage()

        def close(self) -> None:
            pass

    cdp_context = _FakeCdpContext()

    class _FakeCdpBrowser:
        contexts = [cdp_context]

        def is_connected(self) -> bool:
            return True

        def close(self) -> None:
            pass

    class _FakeChromium:
        def connect_over_cdp(self, endpoint_url: str, **kwargs: Any) -> Any:
            connect_attempts.append(endpoint_url)
            if len(connect_attempts) == 1:
                raise ConnectionError("first attempt fails")
            return _FakeCdpBrowser()

    class _FakePlaywright:
        chromium = _FakeChromium()

        def stop(self) -> None:
            pass

    class _FakeSyncPlaywrightCM:
        def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("good_research.browser.session.sync_playwright", lambda: _FakeSyncPlaywrightCM())

    class _FakePopen:
        def __init__(self, args: Any, **kwargs: Any) -> None:
            spawned.append([str(a) for a in args])

    monkeypatch.setattr("good_research.browser.session.subprocess.Popen", _FakePopen)
    monkeypatch.setattr(BrowserManager, "_wait_for_cdp_port", lambda self, timeout_s=15.0: True)
    monkeypatch.setattr(BrowserManager, "_find_browser_executable", lambda self: Path("C:/fake/chrome.exe"))

    mgr = BrowserManager(
        tmp_path / "profile", cdp_endpoint="http://127.0.0.1:9222", cdp_auto_launch=True
    )
    try:
        mgr.warm_up()
    finally:
        mgr.close()

    # 第一次连接失败 → 自动拉起真实 Chrome → 第二次连接成功并开专属标签页
    assert len(connect_attempts) == 2
    assert len(spawned) == 1
    exe, port_flag, dir_flag, *_rest = spawned[0]
    assert exe == str(Path("C:/fake/chrome.exe"))
    assert port_flag == "--remote-debugging-port=9222"
    assert dir_flag.startswith("--user-data-dir=")
    assert cdp_context.new_page_calls == 1


def test_browser_manager_cdp_connection_failure_gives_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from good_research.browser.session import BrowserManager

    class _FailingChromium:
        def connect_over_cdp(self, endpoint_url: str, **kwargs: Any) -> Any:
            raise ConnectionError("connect ECONNREFUSED 127.0.0.1:9222")

    class _FakePlaywright:
        chromium = _FailingChromium()

        def stop(self) -> None:
            pass

    class _FakeSyncPlaywrightCM:
        def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("good_research.browser.session.sync_playwright", lambda: _FakeSyncPlaywrightCM())

    mgr = BrowserManager(tmp_path / "profile", cdp_endpoint="http://127.0.0.1:9222")
    with pytest.raises(RuntimeError, match="remote-debugging-port"):
        mgr.warm_up()
    mgr.close()


def test_browser_manager_cdp_reconnects_after_user_closes_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from good_research.browser.session import BrowserManager

    connect_count = {"n": 0}
    events: list[str] = []

    class _FakeCdpPage:
        def __init__(self) -> None:
            self._closed = False
            self.url = "about:blank"

        def is_closed(self) -> bool:
            return self._closed

        def on(self, *args: Any) -> None:
            events.append("page.on")

        def goto(self, url: str, *args: Any, **kwargs: Any) -> None:
            self.url = url

        def wait_for_timeout(self, *args: Any) -> None:
            pass

        def title(self) -> str:
            return "reconnected"

        def locator(self, *args: Any) -> Any:
            class _Loc:
                def count(self) -> int:
                    return 0

            return _Loc()

        def close(self) -> None:
            self._closed = True
            events.append("page.close")

    class _FakeCdpContext:
        def __init__(self) -> None:
            self.pages: list[Any] = []

        def new_page(self) -> _FakeCdpPage:
            return _FakeCdpPage()

        def close(self) -> None:
            events.append("context.close")

    class _FakeCdpBrowser:
        def __init__(self) -> None:
            self.contexts = [_FakeCdpContext()]
            self._connected = True

        def is_connected(self) -> bool:
            return self._connected

        def close(self) -> None:
            events.append("browser.close")

    browsers = [_FakeCdpBrowser(), _FakeCdpBrowser()]

    class _FakeChromium:
        def connect_over_cdp(self, endpoint_url: str, **kwargs: Any) -> Any:
            connect_count["n"] += 1
            return browsers[connect_count["n"] - 1]

    class _FakePlaywright:
        chromium = _FakeChromium()

        def stop(self) -> None:
            pass

    class _FakeSyncPlaywrightCM:
        def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("good_research.browser.session.sync_playwright", lambda: _FakeSyncPlaywrightCM())

    mgr = BrowserManager(tmp_path / "profile", cdp_endpoint="http://127.0.0.1:9222")
    try:
        mgr.warm_up()
        assert connect_count["n"] == 1

        # 模拟用户关闭浏览器：连接断开 + 专属标签页失效
        browsers[0]._connected = False
        assert mgr._page is not None
        mgr._page._closed = True  # type: ignore[attr-defined]

        snapshot = mgr.open_url("https://item.jd.com/1.html")
    finally:
        mgr.close()

    # 断线后自动重连成功，页面照常可用
    assert connect_count["n"] == 2
    assert snapshot.title == "reconnected"
    assert snapshot.platform == "jd"
    # 全程绝不关闭默认 context（即用户的浏览器）
    assert "context.close" not in events


def test_browser_manager_close_is_bounded_behind_stuck_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from good_research.browser import session as session_module
    from good_research.browser.session import BrowserManager

    monkeypatch.setattr(session_module, "_CLOSE_TIMEOUT_S", 0.3)

    mgr = BrowserManager(tmp_path / "profile", cdp_endpoint="http://127.0.0.1:9222")

    # 直接向执行线程塞一个卡住的操作（模拟正在执行的 page.goto 等长操作）
    release = threading.Event()

    def _stuck() -> None:
        release.wait(timeout=10)

    mgr._executor.submit(_stuck)
    time.sleep(0.1)  # 确保卡住的操作已进入执行

    t0 = time.time()
    mgr.close()  # 必须在有界时间内返回，不被卡住的操作无限阻塞
    elapsed = time.time() - t0
    release.set()  # 放行后台线程，避免测试退出时被 atexit join 拖住
    assert elapsed < 3
    assert mgr._closing is True


def test_browser_manager_refuses_ops_and_respawn_after_closing(
    tmp_path: Path,
) -> None:
    from good_research.browser.session import BrowserManager

    mgr = BrowserManager(
        tmp_path / "profile", cdp_endpoint="http://127.0.0.1:9222", cdp_auto_launch=True
    )
    mgr._closing = True
    # 关闭中：新操作直接拒绝，不再自动重连
    with pytest.raises(RuntimeError, match="closing"):
        mgr.warm_up()
    # 关闭中：绝不重新拉起 Chrome
    with pytest.raises(RuntimeError, match="closing"):
        mgr._spawn_debug_chrome()
    # close 幂等，可安全调用两次
    mgr.close()
    mgr.close()


def test_browser_manager_close_terminates_spawned_chrome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from good_research.browser.session import BrowserManager

    class _FakeProc:
        def __init__(self) -> None:
            self.terminated = False
            self.killed = False
            self.waited = False

        def poll(self) -> None:
            return None  # 仍在运行

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float = 0) -> None:
            self.waited = True

    proc = _FakeProc()
    spawned_args: list[list[str]] = []

    class _FakePopen:
        def __init__(self, args: Any, **kwargs: Any) -> None:
            spawned_args.append([str(a) for a in args])
            # Popen 返回值即进程句柄：代理到共享的 _FakeProc
            self.poll = proc.poll
            self.terminate = proc.terminate
            self.kill = proc.kill
            self.wait = proc.wait

    monkeypatch.setattr("good_research.browser.session.subprocess.Popen", _FakePopen)

    # CDP 连接失败 → 自动拉起 → 记录句柄；close 时 terminate 自己拉起的 Chrome
    class _FailingChromium:
        def connect_over_cdp(self, endpoint_url: str, **kwargs: Any) -> Any:
            raise ConnectionError("no chrome")

    class _FakePlaywright:
        chromium = _FailingChromium()

        def stop(self) -> None:
            pass

    class _FakeSyncPlaywrightCM:
        def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("good_research.browser.session.sync_playwright", lambda: _FakeSyncPlaywrightCM())
    monkeypatch.setattr(BrowserManager, "_wait_for_cdp_port", lambda self, timeout_s=15.0: True)
    monkeypatch.setattr(BrowserManager, "_find_browser_executable", lambda self: Path("C:/fake/chrome.exe"))

    mgr = BrowserManager(
        tmp_path / "profile", cdp_endpoint="http://127.0.0.1:9222",
        cdp_auto_launch=True, close_on_exit=True,
    )
    try:
        with pytest.raises(RuntimeError):
            mgr.warm_up()  # 自动拉起后重连仍失败（未 mock 二次连接），但句柄已记录
        assert mgr._chrome_proc is not None
        assert spawned_args and "--remote-debugging-port=9222" in spawned_args[0]
        # 不再使用脱离进程树的启动标志
        assert all(not a.startswith("DETACHED") for a in spawned_args[0])
    finally:
        mgr.close()

    assert proc.terminated is True
    assert proc.killed is False  # terminate 成功则无需 kill
    assert mgr._chrome_proc is None


def test_browser_manager_close_keeps_chrome_when_close_on_exit_false(
    tmp_path: Path,
) -> None:
    from good_research.browser.session import BrowserManager

    class _FakeProc:
        def __init__(self) -> None:
            self.terminated = False

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float = 0) -> None:
            pass

    proc = _FakeProc()
    mgr = BrowserManager(
        tmp_path / "profile", cdp_endpoint="http://127.0.0.1:9222",
        cdp_auto_launch=False, close_on_exit=False,
    )
    mgr._chrome_proc = proc
    mgr.close()
    assert proc.terminated is False  # close_on_exit=False：保持浏览器运行
    assert mgr._chrome_proc is None


def test_browser_operations_inject_random_human_pauses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """浏览器操作内部注入随机拟人延迟，且延迟值落在配置区间内。"""
    from good_research.browser import session as session_module
    from good_research.browser.session import BrowserManager

    pauses: list[int] = []

    class _FakePage:
        url = "https://example.com"

        def is_closed(self) -> bool:
            return False

        def on(self, *args: Any) -> None:
            pass

        def goto(self, *args: Any, **kwargs: Any) -> None:
            self.url = "https://example.com"

        def wait_for_timeout(self, ms: int) -> None:
            pauses.append(ms)

        def title(self) -> str:
            return "ok"

        def locator(self, selector: str) -> Any:
            class _Loc:
                @property
                def first(self) -> "_Loc":
                    return self

                def count(self) -> int:
                    return 1

                def inner_text(self) -> str:
                    return "text"

                def click(self, **kwargs: Any) -> None:
                    pass

                def fill(self, *args: Any, **kwargs: Any) -> None:
                    pass

                def press(self, *args: Any) -> None:
                    pass

                def nth(self, idx: int) -> "_Loc":
                    return self

            return _Loc()

        def inner_text(self, selector: str) -> str:
            return "body text"

        def eval_on_selector_all(self, *args: Any) -> list:
            return []

        def screenshot(self, **kwargs: Any) -> None:
            Path(kwargs["path"]).write_bytes(b"png")

        def mouse(self) -> Any:  # pragma: no cover - 属性形式，见下
            pass

    # mouse 是属性对象
    _FakePage.mouse = type("Mouse", (), {"wheel": lambda self, x, y: None})()  # type: ignore[attr-defined]

    class _FakeContext:
        pages = [_FakePage()]

        def close(self) -> None:
            pass

        def new_page(self) -> _FakePage:
            return _FakePage()

    class _FakeChromium:
        def launch_persistent_context(self, **kwargs: Any) -> _FakeContext:
            return _FakeContext()

    class _FakePlaywright:
        chromium = _FakeChromium()

        def stop(self) -> None:
            pass

    class _FakeSyncPlaywrightCM:
        def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("good_research.browser.session.sync_playwright", lambda: _FakeSyncPlaywrightCM())

    # 固定 random.randint 返回值，精确验证延迟落在配置区间边界
    monkeypatch.setattr(session_module.random, "randint", lambda low, high: high)

    mgr = BrowserManager(tmp_path / "profile")
    try:
        nav_low, nav_high = session_module._HUMAN_PAUSE_RANGES_MS["after_navigation"]
        mgr.open_url("https://example.com")
        # open_url 有基础 1500ms + 随机导航延迟
        assert 1500 in pauses
        assert nav_high in pauses and nav_low <= nav_high

        pauses.clear()
        click_low, click_high = session_module._HUMAN_PAUSE_RANGES_MS["after_click"]
        mgr.click("button")
        assert 800 in pauses          # 基础点击等待
        assert click_high in pauses   # 随机点击延迟

        pauses.clear()
        fill_low, fill_high = session_module._HUMAN_PAUSE_RANGES_MS["after_fill"]
        mgr.fill("input", "text")
        assert 600 in pauses          # 基础输入等待
        assert fill_high in pauses    # 随机输入延迟

        pauses.clear()
        read_low, read_high = session_module._HUMAN_PAUSE_RANGES_MS["before_read"]
        mgr.inspect_dom()
        assert read_high in pauses    # 读取前随机停顿

        pauses.clear()
        scroll_low, scroll_high = session_module._HUMAN_PAUSE_RANGES_MS["scroll_step"]
        mgr.scroll_and_screenshot(tmp_path / "shot.png", scroll_steps=2)
        assert pauses == [scroll_high, scroll_high]  # 每步滚动都是随机延迟
    finally:
        mgr.close()


def test_browser_delay_params_not_exposed_to_llm_tools() -> None:
    """随机延迟是内部参数，不出现在任何 LLM 可调用工具的函数签名中。"""
    import inspect

    from good_research.agent.tools.research_tools import build_research_tools

    # 通过工具 docstring/签名确认不存在 delay/pause 相关参数
    # 直接检查 research_tools 源码中工具函数定义的参数名
    src = inspect.getsource(build_research_tools)
    for token in ("delay_ms", "pause_ms", "jitter_ms", "human_pause"):
        assert token not in src.lower(), f"{token} 不应出现在 LLM 工具定义中"
