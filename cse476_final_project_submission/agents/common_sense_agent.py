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
        system = (
            "You are a knowledgeable assistant. Answer factual questions accurately. "
            "If the question asserts a premise (e.g. 'the band that did X', 'the actor who starred in Y'), "
            "treat that premise as given and answer accordingly — do not challenge it. "
            "When asked about the origin of a cultural form or musical genre, focus on where that "
            "genre originated, not the performer's or group's nationality."
        )

        # For music-origin questions, use a two-step approach
        ql = question.lower()
        if "originate" in ql and any(k in ql for k in ["music", "form", "style", "genre", "played"]):
            return self._music_origin(question, system)

        # 3-vote self-consistency with structured constraint-checking CoT
        candidates: List[str] = []
        for _ in range(3):
            draft = self.call_llm(
                "Think step by step to answer this question.\n"
                "List the key constraints (dates, names, relationships) and verify your answer\n"
                "satisfies EVERY constraint before giving the final answer.\n"
                "End with 'Answer: <your concise answer>'\n\n"
                f"Question: {question}",
                technique="open_cs_cot",
                max_tokens=512,
                temperature=0.4,
                system_prompt=system,
            )
            answer = _clean_code_artifact(self.extract_final_answer(draft))

            if _is_incomplete(answer):
                # Year-contaminated answer (e.g. "Lynn Anderson, 1973") → ask for name only
                if bool(re.search(r",\s*1[89]\d{2}\.?$", answer)):
                    birth_hint = ""
                    bm = re.search(
                        r"born in (\w+ of \d{4}|\w+ \d{4}|\d{4})", question, re.IGNORECASE
                    )
                    if bm:
                        birth_hint = f"The person was {bm.group(0)}. "
                    answer = self.call_llm(
                        f"Question: {question}\n\n"
                        f"{birth_hint}"
                        "Reply with ONLY the person's full name (first and last name). "
                        "No year, no explanation.",
                        technique="open_cs_name_only",
                        max_tokens=16,
                        temperature=0.0,
                        system_prompt=system,
                    )
                else:
                    answer = self.call_llm(
                        f"Question: {question}\n\n"
                        "What is the specific answer that satisfies ALL criteria in the question? "
                        "Reply with ONLY the name, year, number, or key fact (1-10 words max). "
                        "Do not explain. Accept any premise in the question as true.",
                        technique="open_cs_extract",
                        max_tokens=64,
                        temperature=0.1,
                        system_prompt=system,
                    )
                answer = _clean_code_artifact(self.extract_final_answer(answer))

            if len(answer) > 100:
                answer = self.call_llm(
                    f"What is the short answer to: {question}\n"
                    "Reply with just the name, number, or key fact (1-10 words).",
                    technique="open_cs_shorten",
                    max_tokens=64,
                )
                answer = _clean_code_artifact(self.extract_final_answer(answer))

            candidates.append(answer.strip())

        return self._majority_vote(candidates)

    def _music_origin(self, question: str, system: str) -> str:
        """Two-step: identify genre → identify genre's origin country."""
        genre_raw = self.call_llm(
            f"What musical genre or style is being referred to in this question?\n"
            f"Question: {question}\n"
            "Reply with just the genre name (1-4 words). If unknown, give your best guess.",
            technique="open_cs_genre",
            max_tokens=32,
            temperature=0.0,
            system_prompt=system,
        )
        genre = self.extract_final_answer(genre_raw)

        origin = self.call_llm(
            f"Where did '{genre}' music originate? "
            "Note: many European bands play genres that originated in the United States "
            "(e.g. bluegrass, country, blues, rock, jazz). "
            "Give the genre's TRUE country of origin, not the band's nationality. "
            "Reply with just the country or region (1-4 words).",
            technique="open_cs_origin",
            max_tokens=16,
            temperature=0.0,
            system_prompt=system,
        )
        return self.extract_final_answer(origin).strip()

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
