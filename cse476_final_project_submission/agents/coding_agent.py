from __future__ import annotations

import re

from .base_agent import BaseAgent

_CODING_STRONG = (
    "write a python function",
    "implement",
    "def ",
    "self-contained code",
    "class solution",
    "function signature",
    "starting with:",
    "def task_func",
)

_CODING_WEAK = (
    ">>>",
    "the function should",
    "the function should return",
    "the function should output with",
    "required libraries",
)


def detect_coding_domain(question: str) -> bool:
    ql = re.sub(r"\s+", " ", (question or "")).lower().strip()
    if ql.startswith("def "):
        return True
    if any(s in ql for s in _CODING_STRONG):
        return True
    return sum(1 for w in _CODING_WEAK if w in ql) >= 2


def _fix_body(code: str) -> str:
    if not code:
        return ""
    s = code.replace("\r\n", "\n").strip("\n")
    lines = [ln.rstrip() for ln in s.splitlines()]
    s = "\n".join(lines).strip("\n")
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return s
    first = non_empty[0]
    if first.startswith(" ") or first.startswith("\t"):
        return s
    pad = "    "
    return "\n".join(pad + ln if ln.strip() else ln for ln in lines)


class CodingAgent(BaseAgent):
    """Coding tasks: one LLM call for the function body, then light cleanup."""

    def answer(self, question: str) -> str:
        self._reset_budget()
        prompt = (
            "You are a coding agent that implements a Python function from its docstring/spec. "
            "Output ONLY the function body: PEP8 4-space indent, no `def` line, "
            "no markdown fences, no markdown, no explanation.\n\n"
            "Example task:\ndef task_func():\n    \"\"\"Return the string 'ok'.\"\"\"\n"
            "Example answer:\n    return \"ok\"\n\n"
            f"Task:\n{question}"
        )
        raw = self.call_llm(
            prompt,
            technique="coding",
            temperature=0.0,
            max_tokens=896,
        )
        return _fix_body(raw).strip()[:4999]
