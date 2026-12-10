"""Jinja2 prompt rendering utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

_PROMPTS_DIR = Path(__file__).resolve().parent


def render_system_prompt(context: dict[str, Any]) -> str:
    """Render `system_prompt.j2` with strict undefined checking."""
    env = Environment(
        loader=FileSystemLoader(str(_PROMPTS_DIR)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("system_prompt.j2")
    return template.render(**context).strip()
