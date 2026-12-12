"""FastAPI backend providing REST + SSE endpoints and serving the local Web UI."""

from __future__ import annotations

import asyncio
import json
import threading
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from good_research.agent.runner import ResearchSessionRunner
from good_research.config import AppConfig, load_app_config

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_INDEX = _STATIC_DIR / "index.html"
_TERMINAL_EVENT_TYPES = frozenset({"interrupt", "completed", "error"})


class CreateTaskRequest(BaseModel):
    product_url: str = Field(..., min_length=1)
    user_prompt: str | None = None


class ResumeTaskRequest(BaseModel):
    answer: str = Field(..., min_length=1)


class FollowupMessageRequest(BaseModel):
    message: str = Field(..., min_length=1)


class TaskEventHub:
    """Thread-safe per-task event log with live notification and SQLite persistence for replay."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._events: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._persist: Callable[[str, int, dict[str, Any]], None] | None = None
        self._shutdown = False

    def shutdown(self) -> None:
        """服务关闭时唤醒所有等待中的 SSE 流，使其立即退出而非等待超时。"""
        with self._cond:
            self._shutdown = True
            self._cond.notify_all()

    @property
    def is_shutdown(self) -> bool:
        with self._lock:
            return self._shutdown

    def attach_persistence(self, persist: Callable[[str, int, dict[str, Any]], None]) -> None:
        """Attach a DB writer invoked on every published event (history replay)."""
        self._persist = persist

    def current_offset(self, task_id: str) -> int:
        with self._lock:
            return len(self._events[task_id])

    def publish(self, task_id: str, event: dict[str, Any]) -> None:
        with self._cond:
            self._events[task_id].append(event)
            offset = len(self._events[task_id]) - 1
            self._cond.notify_all()
        if self._persist is not None:
            try:
                self._persist(task_id, offset, event)
            except Exception:
                # 持久化失败不影响实时推送
                pass

    def replay(self, task_id: str, event: dict[str, Any]) -> None:
        """Rehydrate an already-persisted event without notifying or re-persisting."""
        with self._cond:
            self._events[task_id].append(event)

    def snapshot_from(self, task_id: str, offset: int) -> list[tuple[int, dict[str, Any]]]:
        with self._lock:
            items = self._events[task_id][offset:]
            return [(offset + idx, item) for idx, item in enumerate(items)]

    def wait_for_events(
        self,
        task_id: str,
        offset: int,
        timeout: float = 0.5,
    ) -> list[tuple[int, dict[str, Any]]]:
        with self._cond:
            if self._shutdown:
                # 关闭中：不再等待，调用方据此立即结束 SSE 流
                return []
            if len(self._events[task_id]) <= offset:
                self._cond.wait(timeout=timeout)
            items = self._events[task_id][offset:]
            return [(offset + idx, item) for idx, item in enumerate(items)]


def _start_background_worker(fn: Callable[[], Any]) -> None:
    thread = threading.Thread(target=fn, daemon=True)
    thread.start()


def create_app(
    config: AppConfig | None = None,
    *,
    runner_factory: Callable[[AppConfig], ResearchSessionRunner] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    state_holder: dict[str, Any] = {}
    hub = TaskEventHub()

    def _get_runner() -> ResearchSessionRunner:
        return state_holder["runner"]

    def _seed_hub_from_history(task_id: str) -> None:
        """服务重启后 hub 为空时，从落库历史补齐事件，保证 offset 与数据库连续。"""
        if hub.current_offset(task_id) == 0:
            for item in _get_runner().db.list_task_events(task_id):
                hub.replay(task_id, item["event"])

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        resolved_config = config or load_app_config()
        factory = runner_factory or (lambda cfg: ResearchSessionRunner(cfg))
        runner = factory(resolved_config)
        state_holder["config"] = resolved_config
        state_holder["runner"] = runner
        hub.attach_persistence(runner.db.append_task_event)
        # 服务启动即拉起持久化浏览器（后台线程执行，避免阻塞事件循环），
        # 首次任务导航不再等待浏览器冷启动；启动失败则让服务直接失败暴露原因。
        await asyncio.to_thread(runner.warm_up_browser)
        try:
            yield
        finally:
            runner.close()

    app = FastAPI(title="GoodResearch", version="0.1.0", lifespan=lifespan)
    app.state.event_hub = hub  # 供自定义 uvicorn Server 在 shutdown 时通知 SSE 立即退出
    # 前端静态资源（style.css / app.js），index.html 本身仍由 / 路由直出
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        if not _STATIC_INDEX.is_file():
            return HTMLResponse("<h1>GoodResearch Web UI missing</h1>", status_code=500)
        # 禁止缓存：保证代码更新后浏览器刷新页面必然拿到最新前端
        return HTMLResponse(
            _STATIC_INDEX.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, must-revalidate"},
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/tasks")
    def list_tasks(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
        runner = _get_runner()
        return [asdict(t) for t in runner.db.list_tasks(limit=limit)]

    @app.post("/api/tasks")
    def create_task(req: CreateTaskRequest) -> dict[str, Any]:
        runner = _get_runner()
        task = runner.prepare_task(req.product_url)
        display_text = f"调研商品：{req.product_url}"
        if req.user_prompt:
            display_text += f"\n关注：{req.user_prompt}"
        hub.publish(task.task_id, {"type": "user_message", "task_id": task.task_id, "text": display_text})
        event_offset = hub.current_offset(task.task_id)

        def _worker() -> None:
            try:
                runner.run_task(
                    task.task_id,
                    user_prompt=req.user_prompt,
                    on_event=lambda ev: hub.publish(task.task_id, ev),
                )
            except Exception:
                # Error event is already emitted and persisted by `run_task`.
                pass

        _start_background_worker(_worker)
        return {
            "task_id": task.task_id,
            "thread_id": task.thread_id,
            "platform": task.platform,
            "status": task.status,
            "event_offset": event_offset,
        }

    @app.get("/api/tasks/{task_id}")
    def get_task_detail(task_id: str) -> dict[str, Any]:
        runner = _get_runner()
        task = runner.db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")

        report_markdown = ""
        images: list[str] = []
        try:
            ws = runner.workspace_manager.get_workspace(task_id)
            if ws.report_path.is_file():
                report_markdown = ws.report_path.read_text(encoding="utf-8")
            if ws.images_dir.is_dir():
                images = sorted(
                    p.name
                    for p in ws.images_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
                )
        except FileNotFoundError:
            pass

        latest_turn = runner.db.get_latest_turn_number(task.thread_id)
        return {
            "task": asdict(task),
            "report_markdown": report_markdown,
            "images": images,
            "turn_count": latest_turn,
        }

    @app.get("/api/tasks/{task_id}/images/{filename}")
    def get_task_image(task_id: str, filename: str) -> FileResponse:
        runner = _get_runner()
        try:
            ws = runner.workspace_manager.get_workspace(task_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        target = (ws.images_dir / filename).resolve()
        if not target.is_relative_to(ws.images_dir.resolve()):
            raise HTTPException(status_code=403, detail="Invalid image path")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(target)

    @app.post("/api/tasks/{task_id}/resume")
    def resume_task(task_id: str, req: ResumeTaskRequest) -> dict[str, Any]:
        runner = _get_runner()
        task = runner.db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")

        _seed_hub_from_history(task_id)
        hub.publish(task_id, {"type": "user_message", "task_id": task_id, "text": req.answer})
        event_offset = hub.current_offset(task_id)

        def _worker() -> None:
            try:
                runner.resume_research(
                    task_id,
                    req.answer,
                    on_event=lambda ev: hub.publish(task_id, ev),
                )
            except Exception:
                pass

        _start_background_worker(_worker)
        return {"task_id": task_id, "status": "running", "event_offset": event_offset}

    @app.post("/api/tasks/{task_id}/messages")
    def send_followup_message(task_id: str, req: FollowupMessageRequest) -> dict[str, Any]:
        runner = _get_runner()
        task = runner.db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")

        _seed_hub_from_history(task_id)
        hub.publish(task_id, {"type": "user_message", "task_id": task_id, "text": req.message})
        event_offset = hub.current_offset(task_id)

        def _worker() -> None:
            try:
                runner.send_followup(
                    task_id,
                    req.message,
                    on_event=lambda ev: hub.publish(task_id, ev),
                )
            except Exception:
                pass

        _start_background_worker(_worker)
        return {"task_id": task_id, "status": "running", "event_offset": event_offset}

    @app.get("/api/tasks/{task_id}/events/history")
    def get_task_events_history(task_id: str) -> list[dict[str, Any]]:
        """Return the full persisted event log (thinking/tool calls/usage) for replay."""
        runner = _get_runner()
        if runner.db.get_task(task_id) is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
        return runner.db.list_task_events(task_id)

    @app.get("/api/tasks/{task_id}/events")
    async def stream_task_events(
        task_id: str,
        since: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        runner = _get_runner()
        if runner.db.get_task(task_id) is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")

        async def _event_generator() -> AsyncIterator[str]:
            cursor = since
            try:
                while True:
                    batch = await asyncio.to_thread(hub.wait_for_events, task_id, cursor, 0.5)
                    if hub.is_shutdown and not batch:
                        # 服务关闭：立即结束 SSE 流，不等 uvicorn 20 秒超时强杀
                        return
                    if batch:
                        for idx, event in batch:
                            cursor = idx + 1
                            ev_type = str(event.get("type", "message"))
                            payload = json.dumps(event, ensure_ascii=False)
                            yield f"id: {idx}\nevent: {ev_type}\ndata: {payload}\n\n"
                            if ev_type in _TERMINAL_EVENT_TYPES:
                                return
                    else:
                        task_row = runner.db.get_task(task_id)
                        if (
                            task_row is not None
                            and task_row.status in ("completed", "failed")
                            and cursor > since
                        ):
                            return
                        yield ": keep-alive\n\n"
            except (asyncio.CancelledError, GeneratorExit):
                # 服务关闭时 uvicorn 强制取消 SSE 连接属预期行为，静默退出避免刷屏回溯
                raise

        return StreamingResponse(_event_generator(), media_type="text/event-stream")

    return app
