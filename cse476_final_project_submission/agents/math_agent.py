from __future__ import annotations

import re
from typing import Optional

from .base_agent import BaseAgent, BudgetExceededError, _SAFE_OPS, _safe_eval


class MathAgent(BaseAgent):
    """
    Domain agent for math questions.
    Routes plain English word problems to chain-of-thought and competition math to self-refine.
    """

    def answer(self, question: str) -> str:
        self._reset_budget()
        q = self._normalize(question)
        # Word problems: plain English with no LaTeX notation
        is_word_problem = not any(k in q for k in ["$", "\\(", "\\[", "\\\\"])
        if is_word_problem:
            raw = self.chain_of_thought(question)
        else:
            raw = self.self_refine(question)
        return raw.strip()[:4999]
