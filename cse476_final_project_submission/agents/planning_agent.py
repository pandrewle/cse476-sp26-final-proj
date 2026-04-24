from __future__ import annotations

import re

from .base_agent import BaseAgent


class PlanningAgent(BaseAgent):
    """Expected output: PDDL-style actions like (feast c a) or (load-truck p1 t0 l0-1)."""

    def answer(self, question: str) -> str:
        self._reset_budget()
        ql = question.lower()

        if "arrange the blocks into stacks" in ql:
            fmt = "(pick-up blue)\n(stack blue yellow)\n(unstack red blue)\n(put-down red)"
        elif "plan logistics" in ql or "plan the logistics" in ql:
            fmt = "(load-truck p1 t0 l0-1)\n(drive-truck t0 l0-1 l0-0 c0)\n(unload-truck p1 t0 l0-0)"
        elif "paltry object" in ql or "sip object" in ql:
            fmt = "(clip o9 o3 o5)\n(wretched o3 o5 o6 o1)\n(tightfisted o9 o3 o6)"
        else:
            fmt = "(feast c a)\n(succumb c)\n(attack b)\n(overcome b c)"

        last_plan = question.rfind("[PLAN]")
        start = max(0, last_plan - 12000) if last_plan != -1 else max(0, len(question) - 12000)
        relevant = question[start:last_plan + 6] if last_plan != -1 else question[-12000:]

        raw = self.call_llm(
            "You are an expert planner. Solve the LAST problem below.\n\n"
            "STEPS:\n"
            "1. List the INITIAL STATE and GOAL STATE\n"
            "2. Identify what needs to change\n"
            "3. For each action, verify preconditions are met BEFORE applying it\n"
            "4. After the last action, verify ALL goals are achieved\n"
            "5. Output ONLY the plan in parenthesized format like:\n"
            f"{fmt}\n\n"
            "Rules: short names (a, b, c), hyphens (pick-up, load-truck), "
            "NO 'from'/'to'/'object' inside parens.\n\n"
            f"{relevant}",
            technique="planning_gen",
            temperature=0.7,
            max_tokens=1500,
        )
        plan = self._extract_plan_lines(raw)
        return plan.strip()[:4999]

    def _extract_plan_lines(self, text: str) -> str:
        """Extract lines that look like PDDL actions from mixed text."""
        plan_lines = [l.strip() for l in text.strip().splitlines()
                      if l.strip().startswith("(") and l.strip().endswith(")")]
        return "\n".join(plan_lines) if plan_lines else text
