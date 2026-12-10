"""Browser, Vision, Tavily, httpx, review dump, CS chat, and report research tools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from tavily import TavilyClient

from good_research.browser.customer_service import (
    PlaywrightChatTransport,
    run_customer_service_flow,
)
from good_research.browser.session import BrowserManager
from good_research.browser.vision_slicer import (
    analyze_images_with_vision,
    download_images_with_httpx,
    slice_tall_image,
)
from good_research.config import AppConfig
from good_research.storage.database import SQLiteStorage
from good_research.storage.vectors import PositiveReviewVectorStore
from good_research.storage.workspace import TaskWorkspaceManager


@dataclass(frozen=True, slots=True)
class ResearchToolDeps:
    """Dependencies injected into Playwright/Tavily/Vision/Review research tools."""

    task_id: str
    config: AppConfig
    workspace_manager: TaskWorkspaceManager
    db: SQLiteStorage
    browser: BrowserManager
    chat_model: BaseChatModel
    embeddings: Embeddings
    tavily_client: Any | None = None
    http_client: httpx.Client | None = None


def _resolve_inside_images_dir(images_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (images_dir / candidate).resolve()
    if not resolved.is_relative_to(images_dir.resolve()):
        raise PermissionError(f"Image path must stay inside {images_dir}: {raw_path}")
    return resolved


def build_research_tools(deps: ResearchToolDeps) -> tuple[list[BaseTool], list[BaseTool]]:
    """Build `(core_research_tools, extended_research_tools)` for the active task."""
    tavily = deps.tavily_client or TavilyClient(api_key=deps.config.env.tavily_api_key)

    @tool
    def browser_open_page(url: str) -> str:
        """使用持久化 Playwright 浏览器打开商品页面，自动识别电商平台、触发 XHR 拦截并检测是否需要登录。"""
        snapshot = deps.browser.open_url(url)
        deps.db.update_task(deps.task_id, platform=snapshot.platform)
        payload = {
            "url": snapshot.url,
            "title": snapshot.title,
            "platform": snapshot.platform,
            "login_suspected": snapshot.login_suspected,
            "text_preview": snapshot.text_preview,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @tool
    def tavily_web_search(
        query: str,
        max_results: int = 6,
        search_depth: str = "basic",
        include_domains: list[str] | None = None,
    ) -> str:
        """使用 Tavily 联网搜索站外真实口碑（知乎、B站、小红书、黑猫投诉）及公司工商/涉诉/处罚舆情。"""
        kwargs: dict[str, Any] = {
            "query": query,
            "max_results": max(1, min(max_results, 15)),
            "search_depth": search_depth,
        }
        if include_domains:
            kwargs["include_domains"] = include_domains
        response = tavily.search(**kwargs)
        results = response.get("results", [])
        if not results:
            return f"Tavily 未检索到与 `{query}` 相关的结果。"
        formatted = []
        for idx, item in enumerate(results, start=1):
            formatted.append(
                f"[{idx}] {item.get('title', '无标题')}\n"
                f"URL: {item.get('url', '')}\n"
                f"摘要: {item.get('content', '')}"
            )
        return "\n\n".join(formatted)

    # ---- Extended tools (hidden behind `tool_search` when total tools > 12) ----

    @tool
    def browser_inspect_dom(selector: str | None = None, max_images: int = 40) -> str:
        """提取当前 Playwright 页面（或指定 CSS 选择器区域）的可见文本、图片 URL 与链接。"""
        data = deps.browser.inspect_dom(selector=selector, max_images=max_images)
        return json.dumps(data, ensure_ascii=False, indent=2)

    @tool
    def browser_get_xhr_responses(url_keyword: str = "", limit: int = 15) -> str:
        """读取 Playwright 拦截到的 XHR/Fetch 接口响应（如评论分页 JSON、商品详情接口），可按 URL 关键词过滤。"""
        events = deps.browser.get_network_events(url_keyword=url_keyword, limit=limit)
        if not events:
            return f"未捕获到匹配 `{url_keyword}` 的 XHR/Fetch 响应。"
        payload = [
            {
                "url": ev.url,
                "status": ev.status,
                "resource_type": ev.resource_type,
                "content_type": ev.content_type,
                "body_text": ev.body_text,
            }
            for ev in events
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @tool
    def browser_click_and_type(
        selector: str,
        action: str = "click",
        text: str = "",
        press_enter: bool = False,
    ) -> str:
        """在当前 Playwright 页面执行点击（click）或输入（fill）交互，例如切换差评/追评标签或翻页。

        严禁点击加购、下单、付款、提交订单或发布评价按钮。
        """
        if action == "click":
            current_url = deps.browser.click(selector)
            return f"已点击 `{selector}`，当前页面 URL: {current_url}"
        if action == "fill":
            current_url = deps.browser.fill(selector, text, press_enter=press_enter)
            return f"已在 `{selector}` 输入内容，当前页面 URL: {current_url}"
        raise ValueError(f"Unsupported action {action!r}: expected 'click' or 'fill'.")

    @tool
    def browser_scroll_and_screenshot(
        filename: str = "detail_page.png",
        scroll_steps: int = 4,
        full_page: bool = True,
        auto_slice: bool = True,
    ) -> str:
        """滚动页面触发懒加载图片并截图保存到当前任务目录；若开启 auto_slice，超长图会自动垂直切片。"""
        ws = deps.workspace_manager.get_workspace(deps.task_id)
        safe_name = Path(filename).name
        if not safe_name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            safe_name += ".png"
        target = _resolve_inside_images_dir(ws.images_dir, safe_name)
        deps.browser.scroll_and_screenshot(
            target,
            scroll_steps=scroll_steps,
            full_page=full_page,
        )
        if not auto_slice:
            return json.dumps({"screenshot": str(target), "slices": [str(target)]}, ensure_ascii=False)

        slices = slice_tall_image(
            target,
            ws.images_dir,
            max_height_px=deps.config.user.vision.slice_max_height_px,
            prefix=target.stem,
        )
        return json.dumps(
            {"screenshot": str(target), "slices": [str(p) for p in slices]},
            ensure_ascii=False,
        )

    @tool
    def analyze_detail_images_vision(
        image_urls: list[str] | None = None,
        local_image_paths: list[str] | None = None,
        question: str = "请提取商品详情图中的核心规格参数、材质成分、认证标志与限制条件。",
    ) -> str:
        """下载商品详情长图（或读取任务目录已切片截图），超长图自动切片后分批调用 Vision 模型提炼文本参数。"""
        ws = deps.workspace_manager.get_workspace(deps.task_id)
        slice_paths: list[Path] = []
        max_h = deps.config.user.vision.slice_max_height_px

        if image_urls:
            downloaded = download_images_with_httpx(
                image_urls,
                ws.images_dir,
                client=deps.http_client,
            )
            for raw_path in downloaded:
                slice_paths.extend(
                    slice_tall_image(
                        raw_path,
                        ws.images_dir,
                        max_height_px=max_h,
                        prefix=raw_path.stem,
                    )
                )

        if local_image_paths:
            for item in local_image_paths:
                resolved = _resolve_inside_images_dir(ws.images_dir, item)
                slice_paths.extend(
                    slice_tall_image(
                        resolved,
                        ws.images_dir,
                        max_height_px=max_h,
                        prefix=resolved.stem,
                    )
                )

        if not slice_paths:
            return "未提供可分析的 `image_urls` 或 `local_image_paths`。"

        return analyze_images_with_vision(
            deps.chat_model,
            slice_paths,
            question,
            batch_size=deps.config.user.vision.slices_per_batch,
        )

    @tool
    def dump_positive_reviews(reviews: list[dict[str, Any]]) -> str:
        """将采集到的好评纯文字内容按用户配置上限落盘，并同步写入当前任务的向量检索库。"""
        limit = deps.config.user.reviews.max_positive_reviews_dump
        written = deps.workspace_manager.append_positive_reviews(
            deps.task_id,
            reviews,
            max_limit=limit,
        )
        ws = deps.workspace_manager.get_workspace(deps.task_id)
        indexed = PositiveReviewVectorStore(ws, deps.embeddings).sync_index()
        return (
            f"本次落盘 {written} 条纯文字好评（配置上限 {limit} 条），"
            f"已同步向量化索引 {indexed} 条，后续可通过 `search_positive_reviews` 检索。"
        )

    @tool
    def chat_customer_service(
        question: str,
        input_selector: str,
        message_selector: str,
        send_button_selector: str | None = None,
    ) -> str:
        """与当前页面店铺客服对话：AI 优先，若 AI 超时（默认 10s）或回应不知道则发送“转人工”，再等待人工回复（默认 30s）。"""
        cs_cfg = deps.config.user.customer_service
        transport = PlaywrightChatTransport(
            deps.browser,
            input_selector=input_selector,
            message_selector=message_selector,
            send_button_selector=send_button_selector,
        )
        result = run_customer_service_flow(
            transport,
            question,
            ai_timeout_seconds=float(cs_cfg.ai_timeout_seconds),
            human_trigger_text=cs_cfg.human_trigger_text,
            human_timeout_seconds=float(cs_cfg.human_timeout_seconds),
        )
        return json.dumps(
            {
                "mode": result.mode,
                "answered": result.answered,
                "escalated_to_human": result.escalated_to_human,
                "note": result.note,
                "ai_replies": result.ai_replies,
                "human_replies": result.human_replies,
            },
            ensure_ascii=False,
            indent=2,
        )

    @tool
    def inspect_business_license_vision(
        image_url: str | None = None,
        local_image_path: str | None = None,
    ) -> str:
        """识别店铺公示营业执照或资质图片，提取企业名称、统一社会信用代码、成立时间、注册资本与经营范围。"""
        ws = deps.workspace_manager.get_workspace(deps.task_id)
        targets: list[Path] = []
        if image_url:
            targets.extend(
                download_images_with_httpx(
                    [image_url],
                    ws.images_dir,
                    client=deps.http_client,
                )
            )
        if local_image_path:
            targets.append(_resolve_inside_images_dir(ws.images_dir, local_image_path))
        if not targets:
            return "请提供营业执照的 `image_url` 或任务目录中的 `local_image_path`。"

        prompt = (
            "请识别这张营业执照或企业资质图片，提取以下信息（看不清的字段请明确标注无法辨认，严禁猜测）："
            "1. 企业名称/个体工商户名称；2. 统一社会信用代码；3. 注册资本；4. 成立日期；5. 法定代表人；6. 经营范围。"
        )
        return analyze_images_with_vision(deps.chat_model, targets, prompt, batch_size=2)

    @tool
    def http_fetch_public(url: str, save_filename: str | None = None) -> str:
        """使用 httpx 请求公开静态接口或下载公开文件到当前任务目录（不用于强反爬电商主站）。"""
        ws = deps.workspace_manager.get_workspace(deps.task_id)

        def _do_get(client: httpx.Client) -> httpx.Response:
            resp = client.get(url, follow_redirects=True)
            resp.raise_for_status()
            return resp

        if deps.http_client is not None:
            resp = _do_get(deps.http_client)
        else:
            with httpx.Client(timeout=20.0) as new_client:
                resp = _do_get(new_client)

        if save_filename:
            safe_name = Path(save_filename).name
            target = (ws.root / safe_name).resolve()
            if not target.is_relative_to(ws.root.resolve()):
                raise PermissionError(f"Path escapes workspace: {save_filename}")
            target.write_bytes(resp.content)
            return f"已下载公开资源至 {target}（{len(resp.content)} bytes，status={resp.status_code}）。"

        return resp.text

    @tool
    def save_research_report(report_markdown: str) -> str:
        """将最终结构化商品调研报告写入 `agent_space/<task_id>/report.md` 并标记任务完成。"""
        report_path = deps.workspace_manager.save_report(deps.task_id, report_markdown)
        deps.db.update_task(
            deps.task_id,
            status="completed",
            report_path=report_path,
        )
        return f"调研报告已保存至 {report_path}，任务状态已更新为 completed。"

    core_tools = [browser_open_page, tavily_web_search]
    extended_tools = [
        browser_inspect_dom,
        browser_get_xhr_responses,
        browser_click_and_type,
        browser_scroll_and_screenshot,
        analyze_detail_images_vision,
        dump_positive_reviews,
        chat_customer_service,
        inspect_business_license_vision,
        http_fetch_public,
        save_research_report,
    ]
    return core_tools, extended_tools
