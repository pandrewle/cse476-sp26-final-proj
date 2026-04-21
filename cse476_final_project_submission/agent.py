from __future__ import annotations

import re

from dotenv import load_dotenv

load_dotenv()

from cse476_final_project_submission.agents.math_agent import MathAgent
from cse476_final_project_submission.agents.future_prediction_agent import FuturePredictionAgent


class ReasoningAgent:
    """
    Command center: detects domain and delegates to the appropriate domain agent.
    Does not extend BaseAgent — domain agents handle all LLM calls.
    """

    def __init__(self) -> None:
        self._math_agent = MathAgent()
        self._future_prediction_agent = FuturePredictionAgent()
        # Future agents registered here:
        # self._coding_agent = CodingAgent()
        # self._planning_agent = PlanningAgent()
        # self._common_sense_agent = CommonSenseAgent()

    def __call__(self, question: str) -> str:
        return self.answer(question)

    def answer(self, question: str) -> str:
        domain = self._detect_domain(question)
        if domain == "math":
            return self._math_agent.answer(question)
        if domain == "future_prediction":
            return self._future_prediction_agent.answer(question)
        raise NotImplementedError(f"No agent registered for domain: {domain!r}")

    def _detect_domain(self, question: str) -> str:
        q = re.sub(r"\s+", " ", question).strip()
        ql = q.lower()
        if any(k in ql for k in [
            "self-contained code", "write a python function",
            "implement", "def ", "class solution", "function signature", "starting with:",
        ]):
            return "coding"
        if "predict future events" in ql:
            return "future_prediction"
        if any(k in ql for k in ["plan", "strategy", "steps", "how should", "best way to", "schedule"]):
            return "planning"
        if any(k in q for k in ["$", "\\(", "\\["]) or any(k in ql for k in [
            "equation", "probability", "integer", "triangle", "quadrilateral",
            "find the area", "compute", "solve for", "how many", "calculate",
            "how much", "total", "percent", "average",
        ]):
            return "math"
        return "common_sense"