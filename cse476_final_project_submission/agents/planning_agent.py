from __future__ import annotations

import re

from .base_agent import BaseAgent

#per-domain prompt prefix
_PROMPTS = {
    "depot": "Complete the plan for the LAST depot logistics problem. ",
    "city": "Complete the plan for the LAST logistics problem. ",
    "blocks": "Complete the plan for the LAST block-stacking problem. ",
    "custom": "Complete the plan for the LAST problem. ",
    "feast": "Complete the plan for the LAST problem. ",
}


class PlanningAgent(BaseAgent):
    """Expected output: PDDL-style actions like (feast c a) or (load-truck p1 t0 l0-1)."""

    def answer(self, question: str) -> str:
        self._reset_budget()
        ql = question.lower()

        #detect subdomain
        if "depots" in ql and "hoist" in ql: domain = "depot"
        elif "plan logistics" in ql or "plan the logistics" in ql: domain = "city"
        elif "arrange the blocks into stacks" in ql: domain = "blocks"
        elif "paltry object" in ql or "sip object" in ql: domain = "custom"
        else: domain = "feast"

        #worked examples as context
        last_plan = question.rfind("[PLAN]")
        start = max(0, last_plan - 12000) if last_plan != -1 else max(0, len(question) - 12000)
        relevant = question[start:last_plan + 6] if last_plan != -1 else question[-12000:]

        #one shot
        raw = self.call_llm(
            _PROMPTS[domain] + "Follow the worked example format exactly. "
            "Output ONLY the action lines.\n\n" + relevant,
            technique="planning_gen", temperature=0.3, max_tokens=1500,
        )
        return self._to_pddl(raw, domain).strip()[:4999]

    def _to_pddl(self, raw: str, domain: str) -> str:
        """strip junk lines and convert to parenthesized pddl"""
        _SKIP = ("initial state", "goal state", "state:", "my plan",
                 "as follows", "[plan", "step ", "note:", "here is", "the plan")
        lines = []
        for l in raw.strip().splitlines():
            l = re.sub(r'^\d+[\.\)]\s*', '', l.strip())
            if l and not any(s in l.lower() for s in _SKIP):
                lines.append(l)
        fn = getattr(self, f"_cvt_{domain}", self._cvt_generic)
        return "\n".join(r for r in (fn(l) for l in lines) if r)

    #drop object and filler words
    def _cvt_feast(self, line: str) -> str:
        s = line.strip("()") if line.startswith("(") else line
        s = re.sub(r'\b(object|from|another|other)\b', '', s, flags=re.I)
        p = s.split()
        return "(" + " ".join(p) + ")" if p else ""

    #hyphenate actions and strip filler
    def _cvt_blocks(self, line: str) -> str:
        s = line.strip("()") if line.startswith("(") else line
        s = s.replace("pick up", "pick-up").replace("put down", "put-down")
        s = re.sub(r'on top of', '', s, flags=re.I)
        s = re.sub(r'\b(the|block|a|from|on)\b', '', s, flags=re.I)
        p = s.split()
        return "(" + " ".join(p) + ")" if p else ""

    #shorten object_X to oX
    def _cvt_custom(self, line: str) -> str:
        s = re.sub(r'object[_]?(\d+)', r'o\1', line, flags=re.I)
        if not s.startswith("("): s = "(" + " ".join(s.split()) + ")"
        return s

    #parse natural language into pddl
    def _cvt_depot(self, line: str) -> str:
        if line.startswith("("): return line
        m = re.match(r'(?:Use\s+)?(\w+)\s+to\s+(\w+)\s+(.+)', line, re.I)
        if m:
            rest = re.sub(r'\b(from|into|at|to)\b', '', m.group(3), flags=re.I)
            return f"({m.group(2)} {m.group(1)} {' '.join(rest.split())})"
        m2 = re.match(r'(\w+)\s+(\w+)\s+(?:from\s+)?(\w+)\s+(?:to\s+)?(\w+)', line, re.I)
        if m2: return f"({m2.group(1)} {m2.group(2)} {m2.group(3)} {m2.group(4)})"
        return "(" + " ".join(line.split()) + ")"

    #shorten names and hyphenate actions
    def _cvt_city(self, line: str) -> str:
        if line.startswith("("): return line
        line = re.sub(r'package[_]?(\d+)', r'p\1', line, flags=re.I)
        line = re.sub(r'truck[_]?(\d+)', r't\1', line, flags=re.I)
        line = re.sub(r'airplane[_]?(\d+)', r'a\1', line, flags=re.I)
        line = re.sub(r'city[_]?(\d+)', r'c\1', line, flags=re.I)
        line = re.sub(r'location[_]?(\d+)[_-](\d+)', r'l\1-\2', line, flags=re.I)
        line = re.sub(r'\b(from|to|at|in|into)\b', '', line, flags=re.I)
        parts = line.split()
        if not parts: return ""
        act, rest = parts[0].lower(), parts[1:]
        has_air = any(a.startswith("a") and a[1:].isdigit() for a in rest)
        if act in ("load", "unload"):
            return f"({act}-{'airplane' if has_air else 'truck'} {' '.join(rest)})"
        if act == "drive": return f"(drive-truck {' '.join(rest)})"
        if act == "fly": return f"(fly-airplane {' '.join(rest)})"
        return "(" + " ".join(parts) + ")"

    def _cvt_generic(self, line: str) -> str:
        return line if line.startswith("(") else "(" + " ".join(line.split()) + ")"
