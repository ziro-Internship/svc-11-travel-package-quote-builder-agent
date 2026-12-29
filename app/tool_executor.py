"""Safe LangChain tool binding, validation, and execution helpers (Day 8).

Reuses the actual Day 6 and Day 7 tools registered in `app.tools`.
Safe retrieval, pricing, and local PDF tools are bound via `llm.bind_tools()`.
External side-effect tools (`send_message`, `create_payment_link`,
`create_calendar_event`) remain strictly behind trusted application-level
approval controls and cannot be authorized by LLM arguments.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Collection, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from app.tools import NEEDS_APPROVAL
from app.tools.database_lookup import database_lookup
from app.tools.document_search import search_travel_documents
from app.tools.hotel_search import search_hotel_rates
from app.tools.pdf_generator import generate_quote_pdf
from app.tools.price_calculator import calc_package_price
from app.tools.sightseeing import get_sightseeing_info
from app.tools.transport_search import search_transport_rates

SchemaT = TypeVar("SchemaT", bound=BaseModel)

# Safe tools bound to the LLM by default (no unapproved external side effects)
SAFE_TOOLS: list[BaseTool] = [
    database_lookup,
    search_hotel_rates,
    search_transport_rates,
    get_sightseeing_info,
    calc_package_price,
    generate_quote_pdf,
]

# Day 10 read-only RAG document search tools (kept separate to preserve Day 8 SAFE_TOOLS contract)
RAG_TOOLS: list[BaseTool] = [
    search_travel_documents,
]

SAFE_TOOL_MAP: dict[str, BaseTool] = {t.name: t for t in SAFE_TOOLS}
SAFE_TOOL_ALLOWLIST: frozenset[str] = frozenset(SAFE_TOOL_MAP.keys())
APPROVAL_GATED_TOOLS: frozenset[str] = frozenset(NEEDS_APPROVAL)


def bind_safe_tools(llm: Any) -> Any:
    """Bind only allowlisted safe Day 6/7 tools to the provided LLM."""
    return llm.bind_tools(SAFE_TOOLS)


def extract_structured_output(
    llm: Any,
    schema: type[SchemaT],
    messages: list[BaseMessage],
) -> SchemaT:
    """Run a separate structured-output stage without mixing tool binding."""
    structured = llm.with_structured_output(schema)
    result = structured.invoke(messages)
    if isinstance(result, schema):
        return result
    if isinstance(result, dict):
        return schema.model_validate(result)
    raise TypeError(
        f"Expected structured output of type '{schema.__name__}', got {type(result).__name__}."
    )


def _tool_error_message(
    tool_call_id: str,
    tool_name: str,
    status: str,
    error: str,
) -> ToolMessage:
    payload = {
        "status": status,
        "tool": tool_name,
        "error": error,
        "message": error,
    }
    return ToolMessage(
        content=json.dumps(payload, ensure_ascii=False),
        tool_call_id=tool_call_id,
        name=tool_name,
    )


def _call_signature(tool_name: str, args: Any) -> str:
    try:
        serialized = json.dumps(args, sort_keys=True, default=str)
    except TypeError:
        serialized = repr(args)
    return f"{tool_name}:{serialized}"


def execute_tool_calls(
    ai_message: AIMessage,
    *,
    tools_map: dict[str, BaseTool] | None = None,
    allowlist: Collection[str] | None = None,
    approved_actions: Collection[str] | None = None,
    max_calls: int = 10,
    max_repeats: int = 2,
) -> list[ToolMessage]:
    """Validate and execute tool calls from an AIMessage safely.

    Enforces:
    - Allowlist check (unknown tools rejected)
    - Trusted application-level approval check for NEEDS_APPROVAL tools
    - Argument validation against each tool's Pydantic `args_schema`
    - Total call limit and repeated identical call limit
    - Matching `tool_call_id` on every returned ToolMessage
    """
    registry = tools_map if tools_map is not None else SAFE_TOOL_MAP
    allowed = frozenset(allowlist) if allowlist is not None else frozenset(registry.keys())
    approved = frozenset(approved_actions) if approved_actions is not None else frozenset()

    tool_calls = getattr(ai_message, "tool_calls", None) or []
    results: list[ToolMessage] = []
    seen_counts: Counter[str] = Counter()

    for idx, call in enumerate(tool_calls):
        tool_name = str(call.get("name", "")).strip()
        tool_call_id = str(call.get("id") or f"missing_id_{idx}")
        raw_args = call.get("args", {})

        # 1. Total call cap
        if idx >= max_calls:
            results.append(
                _tool_error_message(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    status="limit_exceeded",
                    error=f"Tool call limit exceeded (maximum {max_calls} calls per turn).",
                )
            )
            continue

        # 2. Block unauthorized external/approval-gated actions first
        if tool_name in APPROVAL_GATED_TOOLS and tool_name not in approved:
            results.append(
                _tool_error_message(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    status="blocked",
                    error=(
                        f"Unauthorized external action '{tool_name}' blocked: "
                        "explicit trusted human approval is required."
                    ),
                )
            )
            continue

        # 3. Allowlist and registry validation
        if tool_name not in allowed or tool_name not in registry:
            results.append(
                _tool_error_message(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    status="rejected",
                    error=f"Unknown or disallowed tool '{tool_name}'.",
                )
            )
            continue

        # 4. Repeated identical tool call limit
        sig = _call_signature(tool_name, raw_args)
        seen_counts[sig] += 1
        if seen_counts[sig] > max_repeats:
            results.append(
                _tool_error_message(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    status="limit_exceeded",
                    error=(
                        f"Repeated tool call limit exceeded for '{tool_name}' "
                        f"(maximum {max_repeats} identical calls)."
                    ),
                )
            )
            continue

        # 5. Argument type and schema validation
        if not isinstance(raw_args, dict):
            results.append(
                _tool_error_message(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    status="invalid_args",
                    error=f"Tool arguments for '{tool_name}' must be a JSON object/dict.",
                )
            )
            continue

        selected_tool = registry[tool_name]
        args_schema = getattr(selected_tool, "args_schema", None)
        validated_args: dict[str, Any] = raw_args
        if args_schema is not None and hasattr(args_schema, "model_validate"):
            try:
                parsed = args_schema.model_validate(raw_args)
                validated_args = parsed.model_dump()
            except ValidationError as exc:
                results.append(
                    _tool_error_message(
                        tool_call_id=tool_call_id,
                        tool_name=tool_name,
                        status="invalid_args",
                        error=f"Invalid arguments for '{tool_name}': {exc.errors()}",
                    )
                )
                continue

        # 6. Execute tool safely
        try:
            output = selected_tool.invoke(validated_args)
        except Exception as exc:
            results.append(
                _tool_error_message(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    status="error",
                    error=f"Tool '{tool_name}' execution failed: {exc}",
                )
            )
            continue

        content = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
        results.append(
            ToolMessage(
                content=content,
                tool_call_id=tool_call_id,
                name=tool_name,
            )
        )

    return results


__all__ = [
    "APPROVAL_GATED_TOOLS",
    "RAG_TOOLS",
    "SAFE_TOOLS",
    "SAFE_TOOL_ALLOWLIST",
    "SAFE_TOOL_MAP",
    "bind_safe_tools",
    "execute_tool_calls",
    "extract_structured_output",
]
