import json
import os
import random
from socket import timeout
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


API_KEY = os.getenv("OPENAI_API_KEY", "CREATE FROM Voyager Portal")
API_BASE = os.getenv("API_BASE", "https://openai.rc.asu.edu/v1")
MODEL = os.getenv("MODEL_NAME", "qwen3-30b-a3b-instruct-2507")

DEV_PATH = Path("../cse476_final_project_dev_data.json")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


@dataclass
class AgentConfig:
    max_calls_per_question: int = 20
    random_seed: int = 0

    # API settings
    model_name: str = MODEL
    api_key: str = API_KEY
    api_base: str = API_BASE
    max_tokens: int = 256


@dataclass
class CallRecord:
    technique: str
    prompt_preview: str
    metadata: Dict[str, Any] = field(default_factory=dict)

class BudgetExceededError(RuntimeError):
    pass


class APIError(RuntimeError):
    pass


class ReasoningAgent:
    """
    General-purpose reasoning agent with:
    - routing
    - multiple inference-time techniques
    - local retrieval
    - API calling logic kept inside the agent
    """

    def __init__(self) -> None:
        self.config = AgentConfig()
        self.dev_path = DEV_PATH
        self.dev_examples = self._load_dev_examples(self.dev_path)

        self.llm_generate = self._api_llm_generate

        self._call_count = 0
        self._history: List[CallRecord] = []
        random.seed(self.config.random_seed)

    def answer(self, question: str) -> str:
        self._reset_budget()
        domain = self.detect_domain(question)
        features = self.analyze_question(question, domain)
        policy = self.select_policy(question, features)
        answer = self.run_policy(question, features, policy)
        return answer

    # -----------------------------
    # Loading
    # -----------------------------

    def _load_dev_examples(self, path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        data = load_json(path)
        if isinstance(data, list):
            return data
        return []

    # -----------------------------
    # Routing
    # -----------------------------

    def detect_domain(self, question: str) -> str:
        return ""

    def analyze_question(self, question: str, domain: str) -> None:
        return ""

    def select_policy(self, question: str, features: None) -> str:
        return ""

    def run_policy(self, question: str, features: None, policy: str) -> str:
        return ""

    # -----------------------------
    # Inference-time techniques
    # -----------------------------

    # -----------------------------
    # Composite pipelines
    # -----------------------------

    # -----------------------------
    # Prompt helpers and retrieval
    # -----------------------------

    # -----------------------------
    # Local tools
    # -----------------------------

    # -----------------------------
    # Output utilities
    # -----------------------------

    # -----------------------------
    # LLM wrapper
    # -----------------------------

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
                metadata={
                    "temperature": temperature,
                    "system_prompt": system_prompt,
                    "max_tokens": max_tokens,
                },
            )
        )

        options = {
            "temperature": self.config.default_temperature if temperature is None else temperature,
            "system_prompt": system_prompt or self.config.default_system_prompt,
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        return self.llm_generate(prompt, options)

    def _api_llm_generate(self, prompt: str, options: Dict[str, Any]) -> str:
        """
        Built-in OpenAI-compatible API caller for ASU Research Compute.
        """
        url = f"{self.config.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.config.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": options.get("system_prompt", self.config.default_system_prompt),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": options.get("temperature", self.config.default_temperature),
            "max_tokens": options.get("max_tokens", self.config.max_tokens),
        }

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            status = resp.status_code
            hdrs   = dict(resp.headers)
            if status == 200:
                data = resp.json()
                text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                return {"ok": True, "text": text, "raw": data, "status": status, "error": None, "headers": hdrs}
            else:
                # try best-effort to surface error text
                err_text = None
                try:
                    err_text = resp.json()
                except Exception:
                    err_text = resp.text
                return {"ok": False, "text": None, "raw": None, "status": status, "error": str(err_text), "headers": hdrs}
        except requests.RequestException as e:
            return {"ok": False, "text": None, "raw": None, "status": -1, "error": str(e), "headers": {}}

    def _reset_budget(self) -> None:
        self._call_count = 0
        self._history = []

    # Optional debug helper
    def get_call_history(self) -> List[CallRecord]:
        return list(self._history)