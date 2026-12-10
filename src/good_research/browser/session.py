"""Playwright persistent browser manager with XHR/Fetch response interception."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar
from urllib.parse import urlparse

from playwright.sync_api import BrowserContext, Page, Response, sync_playwright

_T = TypeVar("_T")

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


class BrowserManager:
    """Thread-affine persistent Playwright session manager saving credentials to `browser_profile/`."""

    def __init__(
        self,
        profile_dir: Path,
        *,
        headless: bool = False,
        executable_path: str | Path | None = None,
        channel: str | None = None,
        max_network_events: int = 200,
    ) -> None:
        self.profile_dir = profile_dir.resolve()
        self.headless = headless
        self.executable_path = Path(executable_path).resolve() if executable_path else None
        self.channel = channel.strip() if channel and channel.strip() else None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pw-browser")
        self._playwright: Any = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._network_events: deque[NetworkEvent] = deque(maxlen=max_network_events)

    def _run(self, fn: Callable[[], _T]) -> _T:
        return self._executor.submit(fn).result()

    def _ensure_started_on_thread(self) -> Page:
        if self._page is not None and not self._page.is_closed():
            return self._page

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        if self._playwright is None:
            self._playwright = sync_playwright().start()
        if self._context is None:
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

            self._context = self._playwright.chromium.launch_persistent_context(**launch_kwargs)
        pages = self._context.pages
        self._page = pages[0] if pages else self._context.new_page()
        self._attach_network_listener(self._page)
        return self._page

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

    def warm_up(self) -> None:
        """Eagerly launch the browser and its first page before any navigation."""
        self._run(self._ensure_started_on_thread)

    def open_url(self, url: str, *, wait_until: str = "domcontentloaded", timeout_ms: int = 30000) -> PageSnapshot:
        """Navigate to `url`, capture network events, and return page state summary."""

        def _task() -> PageSnapshot:
            page = self._ensure_started_on_thread()
            self._network_events.clear()
            page.goto(url, wait_until=wait_until, timeout=timeout_ms)
            page.wait_for_timeout(1500)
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
            page.wait_for_timeout(800)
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
            page.wait_for_timeout(600)
            return page.url

        return self._run(_task)

    def read_selector_texts(self, selector: str, *, limit: int = 30) -> list[str]:
        """Read non-empty inner texts from elements matching `selector`."""

        def _task() -> list[str]:
            page = self._ensure_started_on_thread()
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
        scroll_delay_ms: int = 500,
        full_page: bool = True,
    ) -> Path:
        """Scroll to trigger lazy-loaded detail images and capture screenshot."""

        def _task() -> Path:
            page = self._ensure_started_on_thread()
            save_path.parent.mkdir(parents=True, exist_ok=True)
            for _ in range(max(0, scroll_steps)):
                page.mouse.wheel(0, 1200)
                page.wait_for_timeout(scroll_delay_ms)
            page.screenshot(path=str(save_path), full_page=full_page)
            return save_path

        return self._run(_task)

    def close(self) -> None:
        """Close Playwright browser context and stop the background thread executor."""

        def _task() -> None:
            if self._context is not None:
                self._context.close()
                self._context = None
                self._page = None
            if self._playwright is not None:
                self._playwright.stop()
                self._playwright = None

        try:
            self._run(_task)
        finally:
            self._executor.shutdown(wait=True)
