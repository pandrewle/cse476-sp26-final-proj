from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY", "CREATE FROM Voyager Portal")
API_BASE = os.getenv("API_BASE", "https://openai.rc.asu.edu/v1")
MODEL = os.getenv("MODEL_NAME", "qwen3-30b-a3b-instruct-2507")


_SAFE_OPS: Dict[str, Any] = {
    "__builtins__": {},
    "abs": abs, "round": round, "int": int, "float": float,
    "min": min, "max": max, "sum": sum, "pow": pow,
    "math": math,
}


def _safe_eval(expr: str) -> Optional[float]:
    try:
        result = eval(expr, _SAFE_OPS, {})  # noqa: S307
        return float(result)
    except Exception:
        return None


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


@dataclass
class AgentConfig:
    max_calls_per_question: int = 20
    default_temperature: float = 0.2
    self_consistency_samples: int = 3
    random_seed: int = 0

    model_name: str = MODEL
    api_key: str = API_KEY
    api_base: str = API_BASE
    request_timeout: int = 90
    max_tokens: int = 512

    default_system_prompt: str = (
        "You are a careful reasoning assistant. "
        "Think through the problem, but reply with only the final answer unless instructed otherwise."
    )
    critique_system_prompt: str = (
        "You are a strict reviewer. Identify correctness, logic, edge-case, and formatting issues concisely."
    )

    tot_beam_width: int = 2
    tot_depth: int = 2
    max_retrieval_examples: int = 3


@dataclass
class CallRecord:
    technique: str
    prompt_preview: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class BudgetExceededError(RuntimeError):
    pass


class APIError(RuntimeError):
    pass


class BaseAgent:
    """
    Shared infrastructure for all domain agents.
    Provides LLM calling, output utilities, and generic reasoning techniques.
    Domain agents extend this class and implement their own `answer()` method.
    """

    def __init__(self) -> None:
        self.config = AgentConfig()
        self._call_count = 0
        self._history: List[CallRecord] = []
        self.llm_generate = self._api_llm_generate
        random.seed(self.config.random_seed)


    
    # infrence technqiues 
    def chain_of_thought(self, question: str) -> str:
        prompt = (
            "Think step-by-step to solve the problem. "
            "Show brief reasoning, then end with: 'Answer: <your final answer>'.\n\n"
            f"Question: {question}"
        )
        raw = self.call_llm(prompt, technique="chain_of_thought", max_tokens=512)
        return self.extract_final_answer(raw)

    def self_consistency(self, question: str, k: Optional[int] = None) -> str:
        raise NotImplementedError

    def self_refine(self, question: str) -> str:
        draft = self.call_llm(
            "Solve the problem step by step. End with 'Answer: <value>' on its own line.\n\n"
            f"Question: {question}",
            technique="self_refine",
            max_tokens=1024,
        )
        critique = self.call_llm(
            "Critique this answer for correctness. Be brief. "
            "If the final answer is wrong or missing, say so explicitly.\n\n"
            f"Question: {question}\nDraft: {draft}",
            technique="self_refine",
            system_prompt=self.config.critique_system_prompt,
        )
        final = self.call_llm(
            "Revise the solution using the critique. "
            "End with 'Answer: <value>' on its own line — just the number or expression, nothing else.\n\n"
            f"Question: {question}\nDraft: {draft}\nCritique: {critique}",
            technique="self_refine",
            max_tokens=1024,
        )
        extracted = self.extract_final_answer(final)
        if len(extracted) > 60 or any(k in extracted for k in ["\\frac", "lfloor", "therefore", "=", "+"]):
            extracted = self.call_llm(
                "What is the final numerical answer to this problem? "
                "Reply with ONLY the number or expression — no words, no derivation.\n\n"
                f"Problem: {question}\n\nSolution: {final}",
                technique="self_refine_extract",
                temperature=0.0,
                max_tokens=32,
            )
        return extracted.strip()

    def verification_pipeline(self, question: str) -> str:
        initial = self.call_llm(
                "Solve this questions using reasoning then return you answer as 'Answer: <your answer>'.\n\n" + question, 
            technique="verification_initial",
            max_tokens=512
        )
        answer = self.extract_final_answer(initial)
        # time to verify 
        verifed = self.call_llm(
            f"Verify that this answer is correct for this questions. The questions is: {question} and the answer is {answer}. If its correct return the  answer else return the correct answer",
            technique="verification_verify",
            max_tokens=80
        )
        verified_answer = self.extract_final_answer(verifed)
        return verified_answer

    def tree_of_thought(self, question: str) -> str:
        paths = []
        for i in range(self.config.tot_beam_width):
            branch = self.call_llm(f" Try approaching this problem with a different line of reasoning {i+1}. go through it step by step going deep, then return your answer as 'Answer: <your answer>'.\n\n{question}",
             technique="tree_of_thought_branch", 
             max_tokens=512)
            paths.append(branch)

        combined_paths = ""
        for i, p in enumerate(paths):
            combined_paths += f"Path {i+1}:\n{p}\n\n"


        bestPath = self.call_llm(
            f"With these different paths, pick the best one that makes the most logical sense. Question : {question}. The paths are : {combined_paths}. Return Answer: <your answer>'.\n\n",
            technique="tree_of_thought_best",
            max_tokens=512
        )
        return self.extract_final_answer(bestPath)

    def decomposition(self, question: str) -> str:
        prompt = (
            "Read this task and respond with a numbered list, max 15 lines, no code. "
            "Each line is one task to satisfy: checks and raises (copy any error text if the prompt gives it), "
            "what to return, any file/db/plot work, libraries they name, weird edge cases.\n\n"
            f"{question}"
        )
        return self.call_llm(
            prompt,
            technique="decomposition",
            temperature=0.0,
            max_tokens=384,
            system_prompt="Only output the numbered list. No title paragraph.",
        )

    def retrieval_augmented_reasoning(self, question: str) -> str:
        raise NotImplementedError

    def context_extraction(self, question: str) -> str:
        raise NotImplementedError

    def numbered_option_pipeline(self, question: str) -> str:
        raise NotImplementedError

    def coding_pipeline(self, question: str) -> str:
        raise NotImplementedError

    def future_prediction_pipeline(self, question: str) -> str:
        raise NotImplementedError

    def planning_pipeline(self, question: str) -> str:
        raise NotImplementedError


    def extract_final_answer(self, text: str) -> str:
        t = text.strip()

        boxed = re.findall(r"\\boxed\{([^{}]+)\}", t)
        if boxed:
            return boxed[-1].strip()

        word_problem_match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", t)
        if word_problem_match:
            return word_problem_match.group(1).replace(",", "").strip()

        ans_match = re.search(r"(?i)answer\s*:\s*(.+)", t)
        if ans_match:
            return ans_match.group(1).strip()

        lines = [line.strip() for line in t.splitlines() if line.strip()]
        if lines:
            return lines[-1]
        return t

    def _normalize(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()


    def call_llm(
        self,
        prompt: str,
        technique: str,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        if self._call_count >= self.config.max_calls_per_question:
            raise BudgetExceededError(
                f"Exceeded per-question call budget of {self.config.max_calls_per_question}."
            )
        self._call_count += 1
        self._history.append(
            CallRecord(
                technique=technique,
                prompt_preview=prompt[:200],
                metadata={"temperature": temperature, "system_prompt": system_prompt, "max_tokens": max_tokens},
            )
        )
        options = {
            "temperature": self.config.default_temperature if temperature is None else temperature,
            "system_prompt": system_prompt or self.config.default_system_prompt,
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        return self.llm_generate(prompt, options)

    def _api_llm_generate(self, prompt: str, options: Dict[str, Any]) -> str:
        url = f"{self.config.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model_name,
            "messages": [
                {"role": "system", "content": options.get("system_prompt", self.config.default_system_prompt)},
                {"role": "user", "content": prompt},
            ],
            "temperature": options.get("temperature", self.config.default_temperature),
            "max_tokens": options.get("max_tokens", self.config.max_tokens),
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            if resp.status_code == 200:
                return resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            try:
                err_text = str(resp.json())
            except Exception:
                err_text = resp.text
            raise APIError(f"API returned status {resp.status_code}: {err_text}")
        except requests.RequestException as e:
            raise APIError(f"Request failed: {e}")

    def _reset_budget(self) -> None:
        self._call_count = 0
        self._history = []

    def get_call_history(self) -> List[CallRecord]:
        return list(self._history)
