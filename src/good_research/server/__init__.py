"""FastAPI web server and lightweight local Web UI for GoodResearch."""

from __future__ import annotations

import argparse
import logging
from typing import Any, Sequence

import uvicorn
from rich.console import Console
from rich.panel import Panel
from uvicorn.server import Server as _UvicornServer

from good_research.config import load_app_config
from good_research.server.app import create_app

__all__ = ["build_parser", "create_app", "main"]


class _GracefulServer(_UvicornServer):
    """在 uvicorn 等待连接关闭之前先通知 SSE 流立即退出，避免白等超时。"""

    async def shutdown(self, sockets: Any = None) -> None:
        app = self.config.app
        hub = getattr(getattr(app, "state", None), "event_hub", None)
        if hub is not None:
            hub.shutdown()
        await super().shutdown(sockets)


def _quiet_uvicorn_shutdown_noise() -> None:
    """抑制关闭阶段的两类已知噪音回溯（不影响其他错误日志）：

    1. uvicorn 超时强制取消挂死 SSE 连接时的 CancelledError 回溯（预期行为）；
    2. uvicorn 收尾重放 SIGINT 触发的 KeyboardInterrupt 回溯（入口已捕获处理）。
    """

    class _ShutdownNoiseFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            msg = record.getMessage()
            if "Exception in ASGI application" in msg:
                return False
            if "During handling of the above exception" in msg:
                return False
            return "Traceback" not in msg or record.exc_info is None or "CancelledError" not in str(
                record.exc_info[1]
            )

    logging.getLogger("uvicorn.error").addFilter(_ShutdownNoiseFilter())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="good-research",
        description="GoodResearch 商品真实反馈调研 Agent（Web UI）",
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Web UI 服务入口：唯一的程序入口，直接启动本地服务。"""
    args = build_parser().parse_args(argv)
    console = Console()
    cfg = load_app_config()
    console.print(
        Panel(
            f"GoodResearch Web UI 启动中：http://{args.host}:{args.port}",
            border_style="green",
        )
    )
    app = create_app(cfg)
    _quiet_uvicorn_shutdown_noise()
    # 有界优雅关闭：自定义 Server 在等待连接前先通知 SSE 立即退出，
    # timeout_graceful_shutdown 作为兜底（连接确有异议时最多 20 秒）。
    # uvicorn 收尾重放 SIGINT 触发的 KeyboardInterrupt 属已知噪音，这里统一拦截。
    try:
        config = uvicorn.Config(
            app, host=args.host, port=args.port, timeout_graceful_shutdown=20
        )
        _GracefulServer(config).run()
    except KeyboardInterrupt:
        console.print("[green]服务已退出（Ctrl+C）。[/green]")
