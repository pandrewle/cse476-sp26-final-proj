from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cse476_final_project_submission.agent import ReasoningAgent

INPUT_PATH = Path("cse_476_final_project_test_data.json")
OUTPUT_PATH = Path("cse_476_final_project_answers.json")


def load_questions(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("expected a JSON list")
    return data


def build_answers(
    block: List[Dict[str, Any]],
    start_idx: int = 0,
    *,
    verbose: bool = False,
) -> List[Dict[str, str]]:
    agent = ReasoningAgent()
    out: List[Dict[str, str]] = []
    n = len(block)
    t0 = time.perf_counter()
    for i, q in enumerate(block):
        g = start_idx + i
        t1 = time.perf_counter()
        try:
            ans = agent.answer(q["input"])
        except Exception:
            if verbose:
                print(f"[{i+1}/{n}] i={g} err", file=sys.stderr, flush=True)
            raise
        dt = time.perf_counter() - t1
        out.append({"output": ans})
        if verbose:
            print(
                f"[{i+1}/{n}] i={g} ok  {len(ans)}ch  {dt:.1f}s",
                file=sys.stderr,
                flush=True,
            )
    if verbose and n:
        print(f"total {time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True)
    return out


def validate_results(questions: List[Dict[str, Any]], answers: List[Dict[str, Any]]) -> None:
    if len(questions) != len(answers):
        raise ValueError("questions and answers length mismatch")
    for i, a in enumerate(answers):
        if "output" not in a:
            raise ValueError(f"row {i}: no output")
        if not isinstance(a["output"], str):
            raise TypeError(f"row {i}: output not a string")
        if len(a["output"]) >= 5000:
            raise ValueError(f"row {i}: output >= 5000 chars")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", type=Path, default=INPUT_PATH)
    ap.add_argument("-o", "--output", type=Path, default=OUTPUT_PATH)
    ap.add_argument("--start", type=int, default=0, metavar="I")
    ap.add_argument("--end", type=int, default=None, metavar="J")
    ap.add_argument(
        "--merge",
        action="store_true",
        help="keep a full n-row file, only overwrite [start, end). creates empty file if missing",
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    all_q = load_questions(args.input)
    n = len(all_q)
    a, b = max(0, args.start), n if args.end is None else args.end
    if a < 0 or b > n or a > b or (args.end is not None and b <= a):
        raise ValueError("bad --start / --end")

    if args.verbose:
        print(f"{args.input} -> {args.output}  merge={args.merge}  [{a},{b}) / {n}", file=sys.stderr)

    if args.merge:
        p = args.output
        if p.is_file():
            with p.open("r", encoding="utf-8") as f:
                answers = json.load(f)
            if not isinstance(answers, list) or len(answers) != n:
                raise ValueError(f"{p.name}: need {n} rows for merge")
        else:
            answers = [{"output": ""} for _ in range(n)]
        chunk = build_answers(all_q[a:b], start_idx=a, verbose=args.verbose)
        for j, row in enumerate(chunk):
            answers[a + j] = row
    else:
        answers = build_answers(all_q[a:b], start_idx=a, verbose=args.verbose)
        p = args.output

    with p.open("w", encoding="utf-8") as f:
        json.dump(answers, f, ensure_ascii=False, indent=2)

    if args.merge:
        validate_results(all_q, answers)
    else:
        validate_results(all_q[a:b], answers)

    if args.merge:
        print(f"wrote {len(answers)} rows to {p}  (rows [{a},{b}) redone)")
    else:
        print(f"wrote {len(answers)} rows to {p}  (slice [{a},{b}) of {n})")


if __name__ == "__main__":
    main()