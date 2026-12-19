"""Stage 2: Receiver error-probability scoring across projected C0-C3 conditions."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel

from axiom.llm_client import LLMClient
from axiom.pipeline import FrozenTrace
from axiom.schema import Condition, estimate_tokens, project_condition


class ReceiverPrediction(BaseModel):
    """Single Stage 2 prediction record for a (trace_id, condition) pair."""

    trace_id: str
    condition: Condition
    p_wrong: float
    predicted_source: str
    prompt_tokens: int
    envelope_tokens: int
    is_wrong: bool


def score_trace_condition(
    trace: FrozenTrace,
    condition: Condition,
    client: LLMClient,
) -> ReceiverPrediction:
    """Replay a frozen trace under `condition` (C0-C3) and return predicted P(Wrong)."""
    projected = project_condition(trace.hop_b, condition)
    user_payload = json.dumps(projected, ensure_ascii=True)
    system_prompt = (
        "ROLE:RECEIVER. Estimate the probability that the incoming claim is wrong [0.0, 1.0] "
        'and its uncertainty source as JSON: {"p_wrong": float, "predicted_source": str}.'
    )
    resp = client.complete(system_prompt, user_payload)
    parsed = _parse_receiver_json(resp.text)

    p_wrong = max(0.0, min(1.0, float(parsed.get("p_wrong", 0.5))))
    predicted_source = str(parsed.get("predicted_source", "unclassified"))
    return ReceiverPrediction(
        trace_id=trace.trace_id,
        condition=condition,
        p_wrong=p_wrong,
        predicted_source=predicted_source,
        prompt_tokens=resp.prompt_tokens,
        envelope_tokens=estimate_tokens(projected),
        is_wrong=trace.is_wrong,
    )


def _parse_receiver_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {"p_wrong": 0.5, "predicted_source": "unclassified"}
