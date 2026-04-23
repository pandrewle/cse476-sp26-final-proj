from __future__ import annotations

import re
from collections import Counter
from typing import List

from .base_agent import BaseAgent


class CommonSenseAgent(BaseAgent):
    """
    Handles context-based QA, numbered multiple-choice, yes/no, and open-ended.
    """

    def answer(self, question: str) -> str:
        self._reset_budget()
        q = self._normalize(question)
        ql = q.lower()

        is_numbered_mc = bool(re.search(r"\d\)\s+\w", q))
        has_context = (
            "answer the question using the context" in ql
            or re.search(r"\bcontext\b\s*:", ql) is not None
        )
        is_yes_no = bool(re.match(
            r"^\s*(is|does|do|are|was|were|has|have|can|could|will|would|should|did)\b",
            ql
        ))

        if is_numbered_mc:
            return self._numbered_mc(question)
        if has_context:
            return self._context_qa(question)
        if len(q) > 500:
            return self._context_qa(question)
        if is_yes_no:
            return self._yes_no(question)
        return self._open_ended(question)


    def _numbered_mc(self, question: str) -> str:
        k = 5
        candidates: List[str] = []
        for idx in range(k):
            raw = self.call_llm(
                "Read the question and numbered options carefully.\n"
                "Many questions test common misconceptions — the correct answer\n"
                "often debunks a popular myth or superstition.\n"
                "Choose the most factually accurate answer.\n"
                "Return ONLY the full text of that option — not the number.\n\n"
                f"{question}\n(Attempt {idx+1})",
                technique="mc_self_consistency",
                temperature=0.7,
            )
            answer = self.extract_final_answer(raw)
            answer = re.sub(r"^\d+\)\s*", "", answer).strip()
            candidates.append(answer)
        return self._majority_vote(candidates)

    def _context_qa(self, question: str) -> str:
        """Extract answer from passage with retry logic."""
        #splitting question from context
        parts = re.split(r'Answer the question using the context\.?\s*', question, maxsplit=1)
        if len(parts) == 2:
            actual_q = parts[0].strip()
            context = parts[1].strip()
            prompt = (
                f"Question: {actual_q}\n\n"
                f"Context: {context}\n\n"
                "Extract the answer from the context. "
                "Reply with ONLY a short phrase (1-5 words). No sentences."
            )
        else:
            #try to find the question in the text
            q_match = re.search(r'^(.+?\?)', question)
            if q_match:
                actual_q = q_match.group(1).strip()
                context = question[q_match.end():].strip()
                prompt = (
                    f"Question: {actual_q}\n\n"
                    f"Context: {context}\n\n"
                    "Find the answer in the context. "
                    "Reply with ONLY a short phrase (1-5 words)."
                )
            else:
                actual_q = question[:200]
                prompt = (
                    "Read the text and answer the question.\n"
                    "Reply with ONLY a short phrase (1-5 words).\n\n"
                    f"{question}"
                )

        raw = self.call_llm(prompt, technique="context_qa", max_tokens=64)
        answer = self.extract_final_answer(raw)

        #retry if answer is too long, echoes question or not in context
        needs_retry = (
            len(answer) > 100
            or "not provide" in answer.lower()
            or "not in context" in answer.lower()
            or "does not" in answer.lower()
            or answer.lower().startswith(actual_q[:15].lower())
        )
        if needs_retry:
            raw = self.call_llm(
                f"The answer IS in the text. Look more carefully.\n"
                f"Question: {actual_q}\n\n"
                f"Text: {question[-3000:]}\n\n"
                "Answer with 1-5 words ONLY:",
                technique="context_qa_retry",
                max_tokens=32,
            )
            answer = self.extract_final_answer(raw)

        return answer

    def _yes_no(self, question: str) -> str:
        """Dedicated yes/no handler with verification."""
        draft = self.call_llm(
            "Answer this yes/no question. Think carefully about edge cases.\n"
            "Reply with ONLY 'True' or 'False'.\n\n"
            f"Question: {question}",
            technique="yes_no_draft",
            temperature=0.0,
            max_tokens=32,
        )
        #verify w/ second opinion
        verify = self.call_llm(
            "A student answered this yes/no question. Is their answer correct?\n"
            "Reply with ONLY 'True' or 'False'.\n\n"
            f"Question: {question}\nStudent answer: {draft}\n\n"
            "Is the student correct? (True/False):",
            technique="yes_no_verify",
            temperature=0.0,
            max_tokens=32,
        )
        #flip if disagree
        draft_bool = "true" in draft.lower()
        verify_agrees = "true" in verify.lower()
        if not verify_agrees:
            return "False" if draft_bool else "True"
        return "True" if draft_bool else "False"

    def _open_ended(self, question: str) -> str:
        #cot for multihop questions
        draft = self.call_llm(
            "Think step by step to answer this question.\n"
            "Break it into parts if needed.\n"
            "End with 'Answer: <your concise answer>'\n\n"
            f"Question: {question}",
            technique="open_cs_cot",
            max_tokens=512,
        )
        answer = self.extract_final_answer(draft)

        #if answer is too verbose ask for just key fact
        if len(answer) > 100:
            answer = self.call_llm(
                f"What is the short answer to: {question}\n"
                "Reply with just the name, number, or key fact (1-10 words).",
                technique="open_cs_extract",
                max_tokens=64,
            )
            answer = self.extract_final_answer(answer)

        return answer.strip()

    def _majority_vote(self, answers: List[str]) -> str:
        if not answers:
            return ""
        normed = [a.strip().lower() for a in answers]
        counts = Counter(normed)
        best = counts.most_common(1)[0][0]
        for a in answers:
            if a.strip().lower() == best:
                return a.strip()
        return best