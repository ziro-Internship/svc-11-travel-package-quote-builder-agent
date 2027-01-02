"""Evaluation framework for Day 14 scripted customer conversations.

Covers:
- Loading and validating the 42 scripted evaluation scenarios in conversations.json
- Executing real multi-turn conversations against the FastAPI + LangGraph application
- Deterministic criterion evaluation, financial verification, RAG groundedness,
  retry validation, security checks, and pass-rate reporting
"""

__all__ = ["evaluator", "runner"]
