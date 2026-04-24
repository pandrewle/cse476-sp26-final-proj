from __future__ import annotations

import ast
import re
import textwrap
from typing import Optional

from .base_agent import BaseAgent

_CODING_STRONG = (
    "write a python function", "implement", "def ", "self-contained code",
    "class solution", "function signature", "starting with:", "def task_func",
)
_CODING_WEAK = (
    ">>>", "the function should", "the function should return",
    "the function should output with", "required libraries",
)
_SYS = (
    "Wrapper already defines `def task_func(...):` and imports. "
    "Send back just the body lines (indented). "
    "Skip imports, `from`, another `def task_func`, markdown, and backtick fences. "
    "Don't leave strings or calls half-open."
)
_GUIDE = (
    "If the writeup quotes a raise or guard, copy that text; same for isinstance shapes. "
    "Use isfile vs exists however the prompt says. "
    "For numpy, stick to the kwargs they show (e.g. size=, low/high); don't bolt on loc/scale you weren't given. "
    "Pickle: however many names they assign from load, unpack all of them. "
    "Nested empty containers sometimes need `not x or not any(x)`—only when that's what they're driving at."
)
_MAX_TOK = 3072
_MAX_CHARS = 12_000
_DECOMP_MIN_LEN = 1400
_TOP_BAD = re.compile(r"^(?:import\s|from\s+\w+\s+import\s|def\s+task_func\b)")


def detect_coding_domain(question: str) -> bool:
    ql = re.sub(r"\s+", " ", (question or "")).lower().strip()
    if ql.startswith("def ") or any(s in ql for s in _CODING_STRONG):
        return True
    return sum(1 for w in _CODING_WEAK if w in ql) >= 2


def _unwrap(text: str) -> str:
    t = (text or "").strip()
    if not t.startswith("```"):
        return t
    t = t[3:].lstrip("\n")
    if t.lower().startswith("python"):
        t = t[6:].lstrip("\n")
    if (end := t.rfind("```")) >= 0:
        t = t[:end]
    return t.strip("\n")


def _fix_body(code: str) -> str:
    if not code:
        return ""
    s = code.replace("\r\n", "\n").strip("\n")
    lines = [ln.rstrip() for ln in s.splitlines()]
    s = "\n".join(lines).strip("\n")
    nonempty = [ln for ln in lines if ln.strip()]
    if not nonempty:
        return s
    if nonempty[0].startswith((" ", "\t")):
        return s
    pad = "    "
    return "\n".join(pad + ln if ln.strip() else ln for ln in lines)


def _stub(question: str, body: str) -> str:
    m = re.search(r"def\s+task_func\s*\([^)]*\)(?:\s*->\s*[^:]+)?\s*:", question, re.M)
    if m:
        return question[m.start() : m.end()].strip() + "\n" + textwrap.indent(body.rstrip(), "    ") + "\n"
    return "def task_func(*args, **kwargs):\n" + textwrap.indent(body.rstrip(), "    ") + "\n"


def _syntax_ok(question: str, body: str) -> tuple[bool, str]:
    try:
        ast.parse(_stub(question, body))
        return True, ""
    except SyntaxError as e:
        return False, f"line {e.lineno or '?'}: {e.msg}"


def _no_strings(s: str) -> str:
    out, i, n = [], 0, len(s)
    while i < n:
        if s[i] in "\"'":
            q, i = s[i], i + 1
            while i < n:
                if s[i] == "\\":
                    i += 2
                    continue
                if s[i] == q:
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _looks_broken(body: str) -> bool:
    t = (body or "").strip()
    if not t:
        return True
    c = _no_strings(t)
    if c.count("(") != c.count(")") or c.count("[") != c.count("]"):
        return True
    lines = [ln for ln in t.splitlines() if ln.strip()]
    if not lines:
        return True
    last = lines[-1].rstrip()
    if last.endswith(("(", "=", "\\")) or re.search(r"\w\.\s*$", last):
        return True
    return bool(re.search(r"\bfor\s+.+\s+in\s+.+$", last) and not last.endswith(":"))


def _bad_imports(body: str) -> int:
    return sum(
        1 for ln in body.splitlines()
        if (s := ln.strip()) and not s.startswith("#") and _TOP_BAD.match(s)
    )


def _score(q: str, body: str) -> tuple[int, int]:
    if not (body or "").strip():
        return (-10_000, 0)
    ok, _ = _syntax_ok(q, body)
    br = _looks_broken(body)
    bad = _bad_imports(body)
    sc = (6000 if ok else 0) + (3000 if not br else 0) - bad * 1200 + min(len(body), 12_000) // 25
    return sc, len(body)


class CodingAgent(BaseAgent):
    def _gen(self, user: str, technique: str, temperature: float = 0.0) -> str:
        raw = self.call_llm(
            user, technique=technique, temperature=temperature,
            max_tokens=_MAX_TOK, system_prompt=_SYS,
        )
        return _fix_body(_unwrap(raw))

    def answer(self, question: str) -> str:
        self._reset_budget()
        return self._pipe(question, self.config.self_consistency_samples)

    def self_consistency(self, question: str, k: Optional[int] = None) -> str:
        self._reset_budget()
        return self._pipe(question, k if k is not None else self.config.self_consistency_samples)

    def _task(self, question: str) -> str:
        if len(question.strip()) < _DECOMP_MIN_LEN:
            return question
        return question + "\n\nScratch checklist:\n" + self.decomposition(question).strip()

    def _pipe(self, question: str, n_samples: int) -> str:
        task = self._task(question)
        n = max(1, min(n_samples, 5))
        temps = [0.0] + [0.15 + 0.12 * i for i in range(max(0, n - 1))]
        bodies = [
            self._gen(
                _GUIDE + f"\n\nPass {i + 1}/{n}: whole body, all branches.\n\n" + task,
                f"coding_draft_{i + 1}",
                temps[i] if i < len(temps) else 0.2,
            )
            for i in range(n)
        ]
        best = max(bodies, key=lambda b: _score(question, b))
        out = self._gen(
            _GUIDE
            + "\n\nReturn only the finished body. Strip stray imports, `def task_func`, and fence markers; "
            "patch truncated lines. Raises and filesystem checks should match the TASK wording.\n\nTASK:\n"
            + task
            + "\n\nDRAFT:\n"
            + best,
            "coding_refine",
            0.0,
        )
        ok, err = _syntax_ok(question, out)
        if not ok:
            out = self._gen(
                _GUIDE
                + f"\n\nParser says: {err}. Make the body legal Python; don't rewrite logic unless you must.\n\nTASK:\n"
                + task
                + "\n\nBODY:\n"
                + out,
                "coding_syntax_repair",
                0.0,
            )
        if _looks_broken(out) or _bad_imports(out) > 0:
            out = self._gen(
                _GUIDE
                + "\n\nStill messy or chopped—give one clean body from the TASK, nothing else.\n\nTASK:\n"
                + task
                + "\n\nPARTIAL:\n"
                + out,
                "coding_finish",
                0.0,
            )
        return out.strip()[:_MAX_CHARS]
