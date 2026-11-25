"""Adapter for POST /v1/systemone (OmniJev/Flide, jaredpalmer/kev, TypeSafe, OpenJev)."""
from __future__ import annotations

import math
from typing import Any

from .base import CanonicalResponse, DecisionAdapter, DecisionBundle


def _validate_probs(qid: str, probs: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in probs.items():
        fv = float(v)
        if not math.isfinite(fv) or fv < -1e-5 or fv > 1.0 + 1e-5:
            raise ValueError(f"Non-finite or out-of-range probability for {qid}.{k}: {v}")
        out[str(k)] = min(1.0, max(0.0, fv))
    total = sum(out.values())
    if total <= 0.0:
        raise ValueError(f"Zero probability mass for {qid}: {probs}")
    return {k: v / total for k, v in out.items()}


class SystemOneAdapter(DecisionAdapter):
    """TypeSafe / Flide / Kev compatible POST /v1/systemone wire adapter."""

    name = "systemone"
    default_endpoint_path = "/v1/systemone"

    def build_payload(self, model: str, bundle: DecisionBundle) -> dict[str, Any]:
        questions: dict[str, dict[str, Any]] = {}
        for q in bundle.questions:
            if q.qtype == "noul":
                qobj: dict[str, Any] = {"type": "noul", "instructions": q.instructions}
                if isinstance(q.criteria, dict) and q.criteria:
                    qobj["criteria"] = q.criteria
                questions[q.qid] = qobj
            elif q.qtype == "choice":
                if not isinstance(q.criteria, dict) or not q.criteria:
                    raise ValueError(f"Choice question '{q.qid}' requires non-empty dict criteria")
                questions[q.qid] = {
                    "type": "choice",
                    "instructions": q.instructions,
                    "criteria": q.criteria,
                }
            elif q.qtype == "score":
                if not isinstance(q.criteria, list) or not q.criteria:
                    raise ValueError(f"Score question '{q.qid}' requires non-empty list criteria")
                questions[q.qid] = {
                    "type": "score",
                    "instructions": q.instructions,
                    "criteria": q.criteria,
                }
            else:
                raise ValueError(f"Unsupported question type: {q.qtype}")
        return {"model": model, "state": bundle.context, "questions": questions}

    def parse_response(self, body: dict[str, Any], bundle: DecisionBundle) -> CanonicalResponse:
        probs_out: dict[str, dict[str, float]] = {}

        # Primary standard format (Flide / TypeSafe / Kev): body["answers"][qid]
        answers = body.get("answers")
        # Legacy Kev helper fallback: body["probabilities"][qid]
        legacy_probs = body.get("probabilities")

        for q in bundle.questions:
            if isinstance(answers, dict) and q.qid in answers:
                ans = answers[q.qid]
                atype = ans.get("type", q.qtype)
                if atype == "noul" and "noul" in ans:
                    p_true = float(ans["noul"])
                    if not math.isfinite(p_true):
                        raise ValueError(f"Non-finite noul probability for {q.qid}: {p_true}")
                    probs_out[q.qid] = _validate_probs(q.qid, {"false": 1.0 - p_true, "true": p_true})
                elif "probabilities" in ans and isinstance(ans["probabilities"], dict):
                    probs_out[q.qid] = _validate_probs(q.qid, ans["probabilities"])
                else:
                    raise ValueError(f"Unrecognized System-One answer structure for '{q.qid}': {ans}")
            elif isinstance(legacy_probs, dict) and q.qid in legacy_probs:
                probs_out[q.qid] = _validate_probs(q.qid, legacy_probs[q.qid])
            else:
                raise KeyError(f"Missing answer for question '{q.qid}' in /v1/systemone response")

        usage = body.get("usage") or {}
        return CanonicalResponse(
            probabilities=probs_out,
            input_tokens=usage.get("input_tokens"),
            output_tokens=int(usage.get("output_tokens", 0) or 0),
            raw=body,
        )
