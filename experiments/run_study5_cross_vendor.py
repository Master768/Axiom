"""Run cross-vendor blind Study 5 verification via Groq (batched & checkpointed to conserve requests)."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import httpx

from axiom.pipeline import load_traces


def _load_groq_key() -> str:
    txt = Path("api_keys.txt").read_text(encoding="utf-8")
    m = re.search(r"(gsk_[A-Za-z0-9_]+)", txt)
    if not m:
        raise RuntimeError("No Groq API key (gsk_...) found in api_keys.txt")
    return m.group(1)


def _format_context(ctx: object) -> str:
    """Compact HotpotQA context formatting to minimize token consumption."""
    if isinstance(ctx, str):
        return ctx
    if isinstance(ctx, list):
        parts = []
        for entry in ctx:
            if isinstance(entry, dict):
                title = entry.get("title", "")
                sents = entry.get("sentences", [])
                body = " ".join(sents) if isinstance(sents, list) else str(sents)
                parts.append(f"[{title}] {body}")
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                title, sents = entry
                body = " ".join(sents) if isinstance(sents, list) else str(sents)
                parts.append(f"[{title}] {body}")
            else:
                parts.append(str(entry))
        return "\n".join(parts)
    if isinstance(ctx, dict):
        titles = ctx.get("title", [])
        sents = ctx.get("sentences", [])
        parts = []
        for t, s in zip(titles, sents):
            body = " ".join(s) if isinstance(s, list) else str(s)
            parts.append(f"[{t}] {body}")
        return "\n".join(parts)
    return str(ctx)


def _build_stratified_50(seed: int = 2026) -> list[dict]:
    """All 28 natural Agent B errors + 22 randomly sampled natural correct tasks = 50 tasks."""
    tasks = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in Path("data/hotpotqa_100.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    nat = [
        tr for tr in load_traces(Path("results/study1_hotpotqa_100/traces.jsonl")) if tr.injection_mode == "none"
    ]
    wrongs = [tr for tr in nat if tr.is_wrong]
    rights = [tr for tr in nat if not tr.is_wrong]
    rng = random.Random(seed)
    rng.shuffle(rights)
    selected = wrongs + rights[: 50 - len(wrongs)]
    rng.shuffle(selected)  # blind order so verifier sees no error/correct clustering
    return [
        {
            "task_id": tr.task_id,
            "question": tasks[tr.task_id]["question"],
            "context": _format_context(tasks[tr.task_id]["context"]),
        }
        for tr in selected
    ]


def _extract_json_array(text: str) -> list[dict]:
    text = text.strip()
    # Strip markdown fences or <think>...</think> blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])
    obj = json.loads(text)
    if isinstance(obj, dict):
        for k in ("results", "answers", "items", "data"):
            if k in obj and isinstance(obj[k], list):
                return obj[k]
    raise ValueError(f"Could not parse JSON array from model output (len={len(text)})")


def _call_groq_batch(
    client: httpx.Client,
    key: str,
    model: str,
    batch: list[dict],
) -> tuple[list[dict], dict]:
    items_txt = "\n\n".join(
        f"ITEM {i+1} | task_id={it['task_id']}\nQ: {it['question']}\nContext:\n{it['context']}"
        for i, it in enumerate(batch)
    )
    prompt = (
        "Answer each HotpotQA question strictly from its provided Context using the shortest exact "
        "entity/span/yes/no answer (matching HotpotQA style). "
        "Return ONLY a JSON object of the form "
        '{"results": [{"task_id": "...", "verified_answer": "...", "post_verify_p_wrong": 0.0-1.0}, ...]}. '
        f"There must be exactly {len(batch)} entries matching the exact task_ids.\n\n{items_txt}"
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1800,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You are a precise factual QA verifier. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in range(4):
        r = client.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=90)
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", 8 + 4 * attempt))
            print(f"  [429] rate limit hit, sleeping {wait:.1f}s...")
            time.sleep(wait)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"Groq HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json_array(content)
        usage = data.get("usage", {})
        meta = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "rem_req": r.headers.get("x-ratelimit-remaining-requests"),
            "rem_tok": r.headers.get("x-ratelimit-remaining-tokens"),
            "lim_req": r.headers.get("x-ratelimit-limit-requests"),
            "lim_tok": r.headers.get("x-ratelimit-limit-tokens"),
        }
        return parsed, meta
    raise RuntimeError("Exceeded retry attempts on Groq 429.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--sleep-sec", type=float, default=6.0)
    parser.add_argument("--limit-batches", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path("results/study5")
    out_dir.mkdir(parents=True, exist_ok=True)
    subset_path = out_dir / "stratified_50_ids.json"
    items = _build_stratified_50()
    if not subset_path.exists():
        subset_path.write_text(json.dumps([it["task_id"] for it in items], indent=2), encoding="utf-8")

    out_path = out_dir / f"{args.tag}_out.jsonl"
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["task_id"]] = row

    pending = [it for it in items if it["task_id"] not in done]
    print(f"[{args.tag}] model={args.model} | already_done={len(done)} | pending={len(pending)} | batch_size={args.batch_size}")
    if not pending:
        return

    key = _load_groq_key()
    n_calls = 0
    with httpx.Client() as client, out_path.open("a", encoding="utf-8") as fh:
        for i in range(0, len(pending), args.batch_size):
            if args.limit_batches and n_calls >= args.limit_batches:
                break
            batch = pending[i : i + args.batch_size]
            parsed, meta = _call_groq_batch(client, key, args.model, batch)
            n_calls += 1
            expected_ids = {b["task_id"] for b in batch}
            written = 0
            for row in parsed:
                tid = str(row.get("task_id", ""))
                if tid in expected_ids and tid not in done:
                    rec = {
                        "task_id": tid,
                        "verified_answer": str(row.get("verified_answer", "")).strip(),
                        "post_verify_p_wrong": max(0.0, min(1.0, float(row.get("post_verify_p_wrong", 0.5)))),
                    }
                    fh.write(json.dumps(rec) + "\n")
                    done[tid] = rec
                    written += 1
            fh.flush()
            print(
                f"  batch {n_calls}: wrote {written}/{len(batch)} | total={len(done)}/50 | "
                f"tok={meta['prompt_tokens']}+{meta['completion_tokens']} | "
                f"rem_req={meta['rem_req']}/{meta['lim_req']} rem_tok={meta['rem_tok']}/{meta['lim_tok']}"
            )
            if i + args.batch_size < len(pending) and (not args.limit_batches or n_calls < args.limit_batches):
                time.sleep(args.sleep_sec)


if __name__ == "__main__":
    main()
