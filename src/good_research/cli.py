"""Rich CLI entry point for GoodResearch (Web UI server, research, and task history)."""

from __future__ import annotations

import argparse
from typing import Any, Callable, Sequence

import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from good_research.agent.runner import ResearchSessionRunner, SessionRunResult
from good_research.config import AppConfig, load_app_config
from good_research.server.app import create_app
from good_research.storage.database import SQLiteStorage


def _print_event(console: Console, event: dict[str, Any]) -> None:
    ev_type = event.get("type")
    if ev_type == "tool_call":
        for tool_item in event.get("tools", []):
            console.print(
                f"[cyan]→ 调用工具:[/cyan] [bold]{tool_item.get('name')}[/bold] {tool_item.get('args')}"
            )
    elif ev_type == "tool_result":
        for res in event.get("results", []):
            console.print(
                f"[green]← 工具返回 ({res.get('name')}):[/green] {res.get('preview')}"
            )
    elif ev_type == "error":
        console.print(f"[red]✖ 执行出错:[/red] {event.get('message')}")


def _display_result(console: Console, result: SessionRunResult) -> None:
    if result.report_path and result.report_path.is_file():
        report_text = result.report_path.read_text(encoding="utf-8")
        console.print(
            Panel(
                Markdown(report_text),
                title=f"调研报告 ({result.task_id})",
                border_style="green",
            )
        )
    elif result.reply:
        console.print(Panel(Markdown(result.reply), title="Agent 回复", border_style="cyan"))


def run_cli_research(
    url: str,
    *,
    prompt: str | None = None,
    config: AppConfig | None = None,
    runner_factory: Callable[[AppConfig], ResearchSessionRunner] | None = None,
    console: Console | None = None,
    ask_fn: Callable[[str], str] | None = None,
    allow_followup: bool = True,
) -> SessionRunResult:
    """Execute an interactive CLI research session with interrupt handling."""
    out = console or Console()
    cfg = config or load_app_config()
    runner = (runner_factory or (lambda c: ResearchSessionRunner(c)))(cfg)
    prompt_user = ask_fn or (lambda q: Prompt.ask(q))

    try:
        out.print(Panel(f"开始调研商品：[bold]{url}[/bold]", border_style="blue"))
        result = runner.start_research(
            url,
            user_prompt=prompt,
            on_event=lambda ev: _print_event(out, ev),
        )

        while result.status == "waiting_user":
            question = result.interrupt_question or "需要你的确认或浏览器登录"
            out.print(Panel(question, title="需要用户接管 / 回复", border_style="yellow"))
            answer = prompt_user("请输入回复（完成登录后直接回复确认）")
            result = runner.resume_research(
                result.task_id,
                answer,
                on_event=lambda ev: _print_event(out, ev),
            )

        _display_result(out, result)

        if allow_followup:
            while True:
                followup = prompt_user("继续追问（直接回车或输入 exit 退出）").strip()
                if not followup or followup.lower() in ("exit", "quit", "q"):
                    break
                result = runner.send_followup(
                    result.task_id,
                    followup,
                    on_event=lambda ev: _print_event(out, ev),
                )
                while result.status == "waiting_user":
                    question = result.interrupt_question or "需要你的确认"
                    out.print(Panel(question, title="需要用户接管 / 回复", border_style="yellow"))
                    answer = prompt_user("请输入回复")
                    result = runner.resume_research(
                        result.task_id,
                        answer,
                        on_event=lambda ev: _print_event(out, ev),
                    )
                _display_result(out, result)

        return result
    finally:
        runner.close()


def list_cli_tasks(
    *,
    limit: int = 20,
    config: AppConfig | None = None,
    console: Console | None = None,
) -> None:
    """Display historical research tasks in a Rich table."""
    out = console or Console()
    cfg = config or load_app_config()
    cfg.ensure_runtime_dirs()
    db = SQLiteStorage(cfg.db_path)
    db.initialize()
    tasks = db.list_tasks(limit=limit)

    table = Table(title="GoodResearch 历史调研任务")
    table.add_column("Task ID", style="cyan")
    table.add_column("平台", style="magenta")
    table.add_column("状态", style="green")
    table.add_column("商品链接")
    table.add_column("更新时间")

    for t in tasks:
        table.add_row(t.task_id, t.platform, t.status, t.product_url, t.updated_at)

    out.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="good-research",
        description="GoodResearch 商品真实反馈调研 Agent",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_cmd = sub.add_parser("serve", help="启动本地 Web UI 服务")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="监听地址")
    serve_cmd.add_argument("--port", type=int, default=8000, help="监听端口")

    research_cmd = sub.add_parser("research", help="在终端直接调研指定商品链接")
    research_cmd.add_argument("url", help="目标商品链接")
    research_cmd.add_argument("--prompt", default=None, help="补充调研关注维度")

    tasks_cmd = sub.add_parser("tasks", help="查看历史调研任务列表")
    tasks_cmd.add_argument("--limit", type=int, default=20, help="显示最近任务数量")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    if args.command == "serve":
        cfg = load_app_config()
        console.print(
            Panel(
                f"GoodResearch Web UI 启动中：http://{args.host}:{args.port}",
                border_style="green",
            )
        )
        app = create_app(cfg)
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.command == "research":
        run_cli_research(args.url, prompt=args.prompt, console=console)
    elif args.command == "tasks":
        list_cli_tasks(limit=args.limit, console=console)
