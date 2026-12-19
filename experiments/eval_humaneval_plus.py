"""Execute Stage 1 HumanEval+ solutions against EvalPlus base_input and plus_input tests."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any

from evalplus.data import get_human_eval_plus


def _is_equal(a: Any, b: Any, atol: float) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            if math.isnan(float(a)) and math.isnan(float(b)):
                return True
            return abs(float(a) - float(b)) <= max(atol, 1e-6)
        except (TypeError, ValueError):
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_is_equal(x, y, atol) for x, y in zip(a, b))
    return a == b


def _worker(
    prompt: str,
    canonical_solution: str,
    candidate_code: str,
    entry_point: str,
    base_inputs: list,
    plus_inputs: list,
    atol: float,
    q: mp.Queue,
) -> None:
    try:
        ref_ns: dict[str, Any] = {}
        exec(prompt + "\n" + canonical_solution, ref_ns)
        ref_fn = ref_ns[entry_point]

        cand_ns: dict[str, Any] = {}
        # Include prompt preamble imports/helpers if candidate omitted them
        exec("from typing import *\nimport math\n" + candidate_code, cand_ns)
        if entry_point not in cand_ns:
            cand_ns = {}
            exec(prompt + "\n" + candidate_code, cand_ns)
        cand_fn = cand_ns[entry_point]

        base_pass = 0
        for inp in base_inputs:
            args = inp if isinstance(inp, list) else [inp]
            expected = ref_fn(*[json.loads(json.dumps(x)) if isinstance(x, (list, dict)) else x for x in args])
            got = cand_fn(*[json.loads(json.dumps(x)) if isinstance(x, (list, dict)) else x for x in args])
            if not _is_equal(got, expected, atol):
                q.put((False, False, f"base_fail_at_{base_pass}"))
                return
            base_pass += 1

        plus_pass = 0
        for inp in plus_inputs[:200]:
            args = inp if isinstance(inp, list) else [inp]
            expected = ref_fn(*[json.loads(json.dumps(x)) if isinstance(x, (list, dict)) else x for x in args])
            got = cand_fn(*[json.loads(json.dumps(x)) if isinstance(x, (list, dict)) else x for x in args])
            if not _is_equal(got, expected, atol):
                q.put((True, False, f"plus_fail_at_{plus_pass}"))
                return
            plus_pass += 1

        q.put((True, True, "all_passed"))
    except Exception as exc:  # noqa: BLE001
        q.put((False, False, f"error:{type(exc).__name__}:{exc}"))


def grade_candidate(prob: dict[str, Any], candidate_code: str, timeout_s: float = 4.0) -> tuple[bool, bool, str]:
    """Return (base_passed, plus_passed, detail) in an isolated subprocess."""
    q: mp.Queue = mp.Queue()
    p = mp.Process(
        target=_worker,
        args=(
            prob["prompt"],
            prob["canonical_solution"],
            candidate_code,
            prob["entry_point"],
            prob["base_input"],
            prob["plus_input"],
            float(prob.get("atol", 0.0) or 0.0),
            q,
        ),
    )
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return False, False, "timeout"
    if not q.empty():
        return q.get()
    return False, False, "no_result"


def main() -> None:
    probs = get_human_eval_plus()
    out_dir = Path("results/humaneval_plus_50")
    results = []
    for b in range(5):
        for line in (out_dir / f"he_out_{b}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["task_id"]
            prob = probs[tid]
            base_ok, plus_ok, detail = grade_candidate(prob, row["hop_b"]["code"])
            results.append(
                {
                    "task_id": tid,
                    "base_passed": base_ok,
                    "plus_passed": plus_ok,
                    "detail": detail,
                }
            )
    (out_dir / "he_base_plus_grades.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    n_base = sum(r["base_passed"] for r in results)
    n_plus = sum(r["plus_passed"] for r in results)
    fails = [r for r in results if not r["plus_passed"]]
    print(f"Total: {len(results)} | base_passed: {n_base}/50 | plus_passed: {n_plus}/50")
    print("Failures:", json.dumps(fails, indent=2))


if __name__ == "__main__":
    main()
