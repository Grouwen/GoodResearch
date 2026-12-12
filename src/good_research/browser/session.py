"""Playwright persistent browser manager with XHR/Fetch response interception."""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import threading
import time
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.thread import _threads_queues, _worker as _executor_worker
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar
from urllib.parse import urlparse
from urllib.request import urlopen

# patchright 是 Playwright 的反检测补丁版（drop-in 替换），修复 Runtime.enable 等
# CDP 协议层泄漏；API 与 playwright 完全兼容，仅在包名层切换。
try:
    from patchright.sync_api import Browser, BrowserContext, Page, Response, sync_playwright

    try:
        from patchright.sync_api import TargetClosedError
    except ImportError:  # pragma: no cover
        from patchright._impl._errors import TargetClosedError
except ImportError:  # pragma: no cover - patchright 未安装时回退原版 playwright
    from playwright.sync_api import Browser, BrowserContext, Page, Response, sync_playwright

    try:
        from playwright.sync_api import TargetClosedError
    except ImportError:  # pragma: no cover - 部分 Playwright 版本未从 sync_api 导出
        from playwright._impl._errors import TargetClosedError

_T = TypeVar("_T")

# close() 等待清理任务的最长秒数：超时后不再阻塞进程退出
_CLOSE_TIMEOUT_S = 5.0

# 拟人化随机延迟区间（毫秒），内部参数，不暴露给 LLM 工具签名。
# 各操作在原有固定等待基础上叠加一个随机抖动，避免固定节奏被行为模型识别。
_HUMAN_PAUSE_RANGES_MS: dict[str, tuple[int, int]] = {
    "after_navigation": (700, 2200),   # 页面导航后停留
    "after_click": (400, 1200),        # 点击后停顿
    "after_fill": (300, 1000),         # 输入后停顿
    "before_read": (120, 500),         # 读取类操作前的轻微停顿
    "scroll_step": (350, 900),         # 每步滚动间隔
}

_PLATFORM_DOMAINS: tuple[tuple[str, str], ...] = (
    ("taobao.com", "taobao"),
    ("tmall.com", "tmall"),
    ("jd.com", "jd"),
    ("3.cn", "jd"),
    ("yangkeduo.com", "pinduoduo"),
    ("pinduoduo.com", "pinduoduo"),
    ("1688.com", "1688"),
    ("xiaohongshu.com", "xiaohongshu"),
    ("xhslink.com", "xiaohongshu"),
    ("douyin.com", "douyin"),
    ("amazon.", "amazon"),
)

_LOGIN_HINTS = (
    "login",
    "passport",
    "signin",
    "请登录",
    "扫码登录",
    "验证",
    "滑块",
    "captcha",
)


def detect_platform(url: str) -> str:
    """Infer e-commerce platform slug from a product URL."""
    host = (urlparse(url).hostname or "").lower()
    for pattern, platform in _PLATFORM_DOMAINS:
        if pattern in host:
            return platform
    if host:
        parts = [p for p in host.split(".") if p and p not in ("www", "m", "item", "detail")]
        return parts[0] if parts else "unknown"
    return "unknown"


@dataclass(frozen=True, slots=True)
class NetworkEvent:
    """Captured XHR/Fetch response summary."""

    url: str
    status: int
    resource_type: str
    content_type: str
    body_text: str


@dataclass(frozen=True, slots=True)
class PageSnapshot:
    """Summary of the active Playwright page after navigation or interaction."""

    url: str
    title: str
    platform: str
    login_suspected: bool
    text_preview: str


class _DaemonThreadPoolExecutor(ThreadPoolExecutor):
    """工作线程为 daemon 的线程池：浏览器调用卡死时不阻塞解释器退出。

    Python 禁止修改已启动线程的 daemon 标记，因此必须在创建线程时（启动前）
    就设置——标准库 ThreadPoolExecutor 未暴露该配置，故重写线程创建逻辑。
    """

    def _adjust_thread_count(self) -> None:
        if self._idle_semaphore.acquire(timeout=0):
            return

        def weakref_cb(_, q=self._work_queue):
            q.put(None)

        num_threads = len(self._threads)
        if num_threads < self._max_workers:
            thread_name = "%s_%d" % (self._thread_name_prefix or self, num_threads)
            t = threading.Thread(
                name=thread_name,
                target=_executor_worker,
                args=(
                    weakref.ref(self, weakref_cb),
                    self._work_queue,
                    self._initializer,
                    self._initargs,
                ),
                daemon=True,  # 关键：创建时即标记，绝不阻塞进程退出
            )
            t.start()
            self._threads.add(t)
            _threads_queues[t] = self._work_queue


class BrowserManager:
    """Thread-affine persistent Playwright session manager.

    默认 `launch` 模式自行启动持久化浏览器；设置 `cdp_endpoint` 后切换为 CDP 模式，
    附加到用户已启动的真实 Chrome（`--remote-debugging-port`），复用其真实
    profile/指纹，断开时不关闭用户的浏览器。
    """

    def __init__(
        self,
        profile_dir: Path,
        *,
        headless: bool = False,
        executable_path: str | Path | None = None,
        channel: str | None = None,
        cdp_endpoint: str | None = None,
        cdp_auto_launch: bool = False,
        close_on_exit: bool = True,
        max_network_events: int = 200,
    ) -> None:
        self.profile_dir = profile_dir.resolve()
        self.headless = headless
        self.executable_path = Path(executable_path).resolve() if executable_path else None
        self.channel = channel.strip() if channel and channel.strip() else None
        self.cdp_endpoint = cdp_endpoint.strip() if cdp_endpoint and cdp_endpoint.strip() else None
        self.cdp_auto_launch = cdp_auto_launch
        self.close_on_exit = close_on_exit
        self._closing = False
        self._executor = _DaemonThreadPoolExecutor(max_workers=1, thread_name_prefix="pw-browser")
        self._playwright: Any = None
        self._cdp_browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        # 自动拉起的 Chrome 进程句柄：仅用于退出时同步关闭自己拉起的浏览器
        self._chrome_proc: Any | None = None
        self._network_events: deque[NetworkEvent] = deque(maxlen=max_network_events)

    def _run(self, fn: Callable[[], _T]) -> _T:
        def _wrapped() -> _T:
            try:
                return fn()
            except TargetClosedError:
                # 操作中途浏览器被用户关闭：重置会话后整体重试一次
                self._reset_session()
                return fn()

        future = self._executor.submit(_wrapped)
        return future.result()

    def _ensure_started_on_thread(self) -> Page:
        if self._closing:
            raise RuntimeError("BrowserManager is closing; refusing new browser operations")
        # 用户可能手动关闭了浏览器：连接已断开时清空缓存，走重连（会再次自动拉起）。
        # 该检查必须先于 page 早退——浏览器进程被强杀时 page.is_closed() 可能仍为 False。
        if self.cdp_endpoint is not None and self._cdp_browser is not None:
            if not self._cdp_browser.is_connected():
                self._reset_session()

        if self._page is not None and not self._page.is_closed():
            return self._page

        if self._playwright is None:
            self._playwright = sync_playwright().start()
        if self._context is None:
            if self.cdp_endpoint is not None:
                self._context = self._connect_over_cdp_on_thread()
            else:
                self._context = self._launch_persistent_context_on_thread()

        try:
            self._page = self._create_page_on_thread()
        except Exception:
            # 竞态兜底：is_connected 检查之后浏览器才被关闭，重置整条链路重建一次
            self._reset_session()
            self._context = self._connect_or_launch_context_on_thread()
            self._page = self._create_page_on_thread()
        self._attach_network_listener(self._page)
        return self._page

    def _connect_or_launch_context_on_thread(self) -> BrowserContext:
        if self.cdp_endpoint is not None:
            return self._connect_over_cdp_on_thread()
        return self._launch_persistent_context_on_thread()

    def _create_page_on_thread(self) -> Page:
        if self.cdp_endpoint is not None:
            # 附加模式下新开一个专属标签页，不接管用户当前正在看的页面
            return self._context.new_page()
        pages = self._context.pages
        return pages[0] if pages else self._context.new_page()

    def _reset_session(self) -> None:
        """清空浏览器缓存引用（不断开 Playwright driver），使下次操作走重连路径。"""
        if self._cdp_browser is not None:
            try:
                # CDP 模式下 close() 仅断开连接，不会关闭浏览器进程
                self._cdp_browser.close()
            except Exception:
                pass
        self._cdp_browser = None
        self._context = None
        self._page = None
        # 走到这里意味着浏览器已被关闭/断开：句柄对应的进程已死，
        # 清掉避免 close() 时对已退出的进程做无意义操作
        self._chrome_proc = None

    def _connect_over_cdp_on_thread(self) -> BrowserContext:
        """Attach to the user-started real Chrome via CDP and reuse its default context.

        连接失败且 `cdp_auto_launch` 开启时，自动以独立进程拉起一个带调试端口的
        真实 Chrome（仅带 remote-debugging/user-data-dir 参数，无 Playwright 痕迹）。
        """
        try:
            self._cdp_browser = self._playwright.chromium.connect_over_cdp(self.cdp_endpoint)
        except Exception as first_error:
            if not (self.cdp_auto_launch and self._is_local_endpoint()):
                raise RuntimeError(self._cdp_error_message(first_error)) from first_error
            self._spawn_debug_chrome()
            if not self._wait_for_cdp_port():
                raise RuntimeError(self._cdp_error_message(first_error)) from first_error
            try:
                self._cdp_browser = self._playwright.chromium.connect_over_cdp(self.cdp_endpoint)
            except Exception as second_error:
                raise RuntimeError(self._cdp_error_message(second_error)) from second_error
        contexts = self._cdp_browser.contexts
        # 默认 context 即真实 profile；极端情况下无 context 时兜底新建
        return contexts[0] if contexts else self._cdp_browser.new_context()

    def _is_local_endpoint(self) -> bool:
        host = (urlparse(self.cdp_endpoint).hostname or "").lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def _find_browser_executable(self) -> Path | None:
        """Locate a real Chrome/Edge executable for auto-launch."""
        candidates: list[Path] = []
        if self.executable_path is not None and self.executable_path.is_file():
            candidates.append(self.executable_path)
        program_dirs = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
            Path(os.environ.get("LOCALAPPDATA", "")),
        ]
        chrome_names = ["chrome.exe", "msedge.exe"] if self.channel != "msedge" else ["msedge.exe", "chrome.exe"]
        for name in chrome_names:
            for base in program_dirs:
                if str(base):
                    candidates.append(base / "Google" / "Chrome" / "Application" / name)
                    candidates.append(base / "Microsoft" / "Edge" / "Application" / name)
        for name in ("chrome", "chrome.exe", "msedge", "msedge.exe"):
            found = shutil.which(name)
            if found:
                candidates.append(Path(found))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _spawn_debug_chrome(self) -> None:
        """Spawn a detached real Chrome with the CDP debug port reusing `profile_dir`."""
        if self._closing:
            # 服务关闭期间绝不重新拉起浏览器（否则用户退出时 Chrome 反复复活）
            raise RuntimeError("BrowserManager is closing; skip auto-launch")
        executable = self._find_browser_executable()
        if executable is None:
            raise RuntimeError(
                "未找到可用的 Chrome/Edge 可执行文件，无法自动拉起调试浏览器。"
                "请在 user_config.json 的 browser.executable_path 指定路径，"
                "或手动执行: chrome.exe --remote-debugging-port=9222 "
                f'--user-data-dir="{self.profile_dir}"'
            )
        port = urlparse(self.cdp_endpoint).port or 80
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        args = [
            str(executable),
            f"--remote-debugging-port={port}",
            f"--user-data-dir={self.profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        # 不再脱离服务进程树：记录句柄，服务退出时按 close_on_exit 同步关闭
        self._chrome_proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _wait_for_cdp_port(self, timeout_s: float = 15.0) -> bool:
        """Poll the CDP `/json/version` endpoint until the browser is ready."""
        url = f"{self.cdp_endpoint.rstrip('/')}/json/version"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                with urlopen(url, timeout=1):
                    return True
            except Exception:
                time.sleep(0.3)
        return False

    def _cdp_error_message(self, cause: Exception) -> str:
        return (
            f"无法通过 CDP 连接真实 Chrome（{self.cdp_endpoint}）：{cause}。"
            f"自动拉起 Chrome 也未能在端口上就绪；可手动执行: "
            f'chrome.exe --remote-debugging-port=9222 --user-data-dir="{self.profile_dir}" '
            "后重试（若 browser_profile 正被另一浏览器实例占用，请先关闭它）。"
        )

    def _launch_persistent_context_on_thread(self) -> BrowserContext:
        """Launch the bundled/real browser with a persistent local profile."""
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": self.headless,
            "viewport": {"width": 1366, "height": 900},
            # 去自动化痕迹：忽略默认的 --enable-automation（它会设置
            # navigator.webdriver 并显示"正受自动化控制"横幅），
            # 并关闭 Blink 的 AutomationControlled 特性。
            "ignore_default_args": ["--enable-automation"],
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        if self.executable_path is not None:
            if not self.executable_path.is_file():
                raise FileNotFoundError(
                    f"Configured browser executable_path does not exist: {self.executable_path}"
                )
            launch_kwargs["executable_path"] = str(self.executable_path)
        elif self.channel is not None:
            launch_kwargs["channel"] = self.channel

        return self._playwright.chromium.launch_persistent_context(**launch_kwargs)

    def _attach_network_listener(self, page: Page) -> None:
        def _on_response(response: Response) -> None:
            try:
                req = response.request
                if req.resource_type not in ("xhr", "fetch"):
                    return
                content_type = response.headers.get("content-type", "")
                if "json" not in content_type.lower() and "text" not in content_type.lower():
                    return
                body = response.text()
                self._network_events.append(
                    NetworkEvent(
                        url=response.url,
                        status=response.status,
                        resource_type=req.resource_type,
                        content_type=content_type,
                        body_text=body[:50_000],
                    )
                )
            except Exception:
                # Ignore transient response-body errors on aborted or redirected requests.
                pass

        page.on("response", _on_response)

    def _human_pause(self, page: Page, kind: str) -> None:
        """在指定 page 上执行一段随机毫秒停顿（内部参数，LLM 不可见）。"""
        low, high = _HUMAN_PAUSE_RANGES_MS.get(kind, (0, 0))
        if high <= 0:
            return
        page.wait_for_timeout(random.randint(low, high))

    def warm_up(self) -> None:
        """Eagerly launch the browser and its first page before any navigation."""
        self._run(self._ensure_started_on_thread)

    def open_url(self, url: str, *, wait_until: str = "domcontentloaded", timeout_ms: int = 30000) -> PageSnapshot:
        """Navigate to `url`, capture network events, and return page state summary."""

        def _task() -> PageSnapshot:
            page = self._ensure_started_on_thread()
            self._network_events.clear()
            page.goto(url, wait_until=wait_until, timeout=timeout_ms)
            page.wait_for_timeout(1500)  # 基础等待：确保 DOM/脚本就绪
            self._human_pause(page, "after_navigation")  # 叠加随机拟人停顿
            final_url = page.url
            title = page.title()
            body_text = page.inner_text("body") if page.locator("body").count() else ""
            lowered = f"{final_url}\n{title}\n{body_text[:1000]}".lower()
            login_suspected = any(hint in lowered for hint in _LOGIN_HINTS)
            return PageSnapshot(
                url=final_url,
                title=title,
                platform=detect_platform(final_url),
                login_suspected=login_suspected,
                text_preview=body_text[:2000],
            )

        return self._run(_task)

    def inspect_dom(self, selector: str | None = None, *, max_images: int = 40) -> dict[str, Any]:
        """Extract visible text, image URLs, and links from the active page or selector."""

        def _task() -> dict[str, Any]:
            page = self._ensure_started_on_thread()
            self._human_pause(page, "before_read")  # 读取前轻微拟人停顿
            root_sel = selector or "body"
            locator = page.locator(root_sel).first
            text = locator.inner_text() if locator.count() else ""
            images = page.eval_on_selector_all(
                f"{root_sel} img" if selector else "img",
                """(els, limit) => els.slice(0, limit).map(el => ({
                    src: el.currentSrc || el.getAttribute('src') || el.getAttribute('data-src') || '',
                    alt: el.getAttribute('alt') || '',
                    width: el.naturalWidth || el.clientWidth || 0,
                    height: el.naturalHeight || el.clientHeight || 0
                })).filter(x => x.src)""",
                max_images,
            )
            links = page.eval_on_selector_all(
                f"{root_sel} a" if selector else "a",
                """(els) => els.slice(0, 40).map(el => ({
                    text: (el.innerText || '').trim(),
                    href: el.href || ''
                })).filter(x => x.text && x.href)""",
            )
            return {
                "url": page.url,
                "title": page.title(),
                "text": text,
                "images": images,
                "links": links,
            }

        return self._run(_task)

    def get_network_events(self, url_keyword: str = "", *, limit: int = 20) -> list[NetworkEvent]:
        """Return captured XHR/Fetch events, optionally filtered by URL substring."""

        def _task() -> list[NetworkEvent]:
            events = list(self._network_events)
            if url_keyword:
                kw = url_keyword.lower()
                events = [ev for ev in events if kw in ev.url.lower()]
            return events[-limit:]

        return self._run(_task)

    def click(self, selector: str, *, timeout_ms: int = 10000) -> str:
        """Click an element matching `selector` and return current page URL."""

        def _task() -> str:
            page = self._ensure_started_on_thread()
            page.locator(selector).first.click(timeout=timeout_ms)
            page.wait_for_timeout(800)  # 基础等待：确保点击效果生效
            self._human_pause(page, "after_click")
            return page.url

        return self._run(_task)

    def fill(self, selector: str, text: str, *, press_enter: bool = False, timeout_ms: int = 10000) -> str:
        """Fill text into an input element and optionally press Enter."""

        def _task() -> str:
            page = self._ensure_started_on_thread()
            loc = page.locator(selector).first
            loc.fill(text, timeout=timeout_ms)
            if press_enter:
                loc.press("Enter")
            page.wait_for_timeout(600)  # 基础等待：确保输入/回车处理完成
            self._human_pause(page, "after_fill")
            return page.url

        return self._run(_task)

    def read_selector_texts(self, selector: str, *, limit: int = 30) -> list[str]:
        """Read non-empty inner texts from elements matching `selector`."""

        def _task() -> list[str]:
            page = self._ensure_started_on_thread()
            self._human_pause(page, "before_read")
            loc = page.locator(selector)
            count = min(loc.count(), limit)
            results: list[str] = []
            for idx in range(count):
                txt = loc.nth(idx).inner_text().strip()
                if txt:
                    results.append(txt)
            return results

        return self._run(_task)

    def scroll_and_screenshot(
        self,
        save_path: Path,
        *,
        scroll_steps: int = 4,
        full_page: bool = True,
    ) -> Path:
        """Scroll to trigger lazy-loaded detail images and capture screenshot."""

        def _task() -> Path:
            page = self._ensure_started_on_thread()
            save_path.parent.mkdir(parents=True, exist_ok=True)
            for _ in range(max(0, scroll_steps)):
                page.mouse.wheel(0, 1200)
                self._human_pause(page, "scroll_step")  # 随机化每步滚动间隔，替代固定节奏
            page.screenshot(path=str(save_path), full_page=full_page)
            return save_path

        return self._run(_task)

    def close(self) -> None:
        """Shut down the session within a bounded time.

        CDP 模式仅断开并关闭专属标签页；手动启动的浏览器保持运行。
        自动拉起的 Chrome 在 `close_on_exit=True` 时随服务退出同步关闭
        （用户手动启动的浏览器不受影响）。清理有界等待，超时不阻塞进程退出。
        """

        def _task() -> None:
            if self._cdp_browser is not None:
                # 默认 context 不允许（也不应该）被关闭，否则会关掉用户的浏览器
                if self._page is not None and not self._page.is_closed():
                    try:
                        self._page.close()
                    except Exception:
                        # 用户可能已手动关闭该标签页
                        pass
                self._cdp_browser.close()  # 仅断开 CDP 连接
                self._cdp_browser = None
                self._context = None
                self._page = None
            elif self._context is not None:
                self._context.close()
                self._context = None
                self._page = None
            if self._playwright is not None:
                self._playwright.stop()
                self._playwright = None

        self._closing = True  # 阻止后续操作自动重连/重新拉起 Chrome
        try:
            future = self._executor.submit(_task)
        except RuntimeError:
            return  # 已经关闭过
        try:
            future.result(timeout=_CLOSE_TIMEOUT_S)
        except Exception:
            # 超时或清理异常都不阻塞进程退出；队列中的清理稍后在后台线程完成
            pass
        finally:
            self._executor.shutdown(wait=False)
        self._close_spawned_chrome()

    def _close_spawned_chrome(self) -> None:
        """关闭本管理器自动拉起的 Chrome（`close_on_exit=False` 或手动启动时跳过）。"""
        proc = self._chrome_proc
        self._chrome_proc = None
        if proc is None or not self.close_on_exit:
            return
        try:
            if proc.poll() is None:  # 仍在运行
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        except Exception:
            # 关闭失败不阻塞进程退出
            pass
