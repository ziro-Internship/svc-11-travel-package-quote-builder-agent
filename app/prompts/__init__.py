"""Reusable prompt loader for the Travel Package Quote Builder Agent (Day 8).

All prompts live in `app/prompts/` as the single source of truth and are
resolved via pathlib relative to this package.
"""
from __future__ import annotations

import re
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent
_SAFE_PROMPT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.md)?$")


def resolve_prompt_path(name: str, prompts_dir: Path | str | None = None) -> Path:
    """Safely resolve a prompt filename inside the prompts directory."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Prompt name must be a non-empty string.")

    raw = name.strip()
    if (
        "\x00" in raw
        or "/" in raw
        or "\\" in raw
        or ".." in raw
        or not _SAFE_PROMPT_NAME_RE.fullmatch(raw)
    ):
        raise ValueError(f"Invalid prompt name: {name!r}. Path traversal is not permitted.")

    filename = raw if raw.endswith(".md") else f"{raw}.md"
    base_dir = Path(prompts_dir).resolve() if prompts_dir is not None else PROMPTS_DIR.resolve()
    target = (base_dir / filename).resolve()

    if not target.is_relative_to(base_dir):
        raise ValueError(f"Resolved prompt path '{target}' escapes prompts directory '{base_dir}'.")

    return target


def load_prompt(name: str, prompts_dir: Path | str | None = None) -> str:
    """Load a Markdown prompt file by name (e.g. 'system' or 'system.md').

    Raises FileNotFoundError if the prompt file does not exist and ValueError
    if the prompt name is invalid or empty.
    """
    path = resolve_prompt_path(name, prompts_dir=prompts_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file '{path.name}' not found in '{path.parent}'.")
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Prompt file '{path.name}' is empty.")
    return content


def load_system_prompt() -> str:
    """Load the core system prompt."""
    return load_prompt("system")


def load_trip_extraction_prompt() -> str:
    """Load the specialized trip requirement extraction prompt."""
    return load_prompt("trip_extraction")


def load_itinerary_planner_prompt() -> str:
    """Load the specialized day-wise itinerary planning prompt."""
    return load_prompt("itinerary_planner")


def load_response_formatter_prompt() -> str:
    """Load the specialized customer-facing response formatting prompt."""
    return load_prompt("response_formatter")


def load_rag_response_prompt() -> str:
    """Load the grounded RAG policy response prompt."""
    return load_prompt("rag_response")


def list_prompts(prompts_dir: Path | str | None = None) -> list[str]:
    """Return sorted list of available prompt stems in the prompts directory."""
    base_dir = Path(prompts_dir).resolve() if prompts_dir is not None else PROMPTS_DIR.resolve()
    if not base_dir.is_dir():
        return []
    return sorted(p.stem for p in base_dir.glob("*.md") if p.is_file())


__all__ = [
    "PROMPTS_DIR",
    "list_prompts",
    "load_itinerary_planner_prompt",
    "load_prompt",
    "load_rag_response_prompt",
    "load_response_formatter_prompt",
    "load_system_prompt",
    "load_trip_extraction_prompt",
    "resolve_prompt_path",
]
