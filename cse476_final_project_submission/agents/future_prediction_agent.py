from __future__ import annotations

import ast
import re

from .base_agent import BaseAgent


class FuturePredictionAgent(BaseAgent):
    def answer(self, question: str) -> str:
        self._reset_budget()
        q = self._normalize(question)

        if self._is_reasoning_style(q):
            raw = self.chain_of_thought(question)
        else:
            raw = self.call_llm(
                question,
                technique="future_prediction_direct",
                temperature=0.6,
                max_tokens=256,
            )
            raw = self.extract_final_answer(raw)

        return self._coerce_output(raw).strip()[:4999]

    def _is_reasoning_style(self, question: str) -> bool:
        if re.search(r"\\boxed\{Yes\}.*\\boxed\{No\}", question):
            return True
        if re.search(r"\\boxed\{[A-Z](?:,\s*[A-Z])*\}", question):
            return True
        if "the outcome be" in question:
            return True
        if "Less than" in question:
            return True
        if "More than" in question:
            return True
        if "Between" in question:
            return True
        if "At least" in question:
            return True
        return False

    def _coerce_output(self, out):
        if isinstance(out, list):
            return repr([str(x).strip() for x in out])

        if isinstance(out, (int, float)):
            return f"[{out}]"

        s = str(out).strip()

        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return repr([str(x).strip() for x in parsed])
            except:
                pass

        if "、" in s or "，" in s or "," in s:
            parts = [p.strip() for p in re.split(r"[、，,]", s) if p.strip()]
            if parts:
                return repr(parts)

        try:
            num = float(s.replace(",", ""))
            if num.is_integer():
                return f"[{int(num)}]"
            return f"[{num}]"
        except:
            pass

        return repr([s])