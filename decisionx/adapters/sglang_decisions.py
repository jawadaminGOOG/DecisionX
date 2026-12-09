"""Adapter for POST /v1/decisions (SGLang Decisions / Multi-Item Scoring API)."""
from __future__ import annotations

import math
from typing import Any

from .base import CanonicalResponse, DecisionAdapter, DecisionBundle
from .systemone import _validate_probs


class SGLangDecisionsAdapter(DecisionAdapter):
    """SGLang POST /v1/decisions wire adapter."""

    name = "sglang-decisions"
    default_endpoint_path = "/v1/decisions"

    def build_payload(self, model: str, bundle: DecisionBundle) -> dict[str, Any]:
        if bundle.media is not None:
            raise ValueError("SGLangDecisionsAdapter does not support multimodal bundles (bundle.media is set)")
        qlist: list[dict[str, Any]] = []
        for q in bundle.questions:
            if q.qtype == "noul":
                qlist.append({
                    "id": q.qid,
                    "type": "yes_no",
                    "question": q.instructions,
                })
            elif q.qtype == "choice":
                if not isinstance(q.criteria, dict) or not q.criteria:
                    raise ValueError(f"Choice question '{q.qid}' requires non-empty dict criteria")
                # Include option descriptions in question text for parity with System-One
                desc = "; ".join(f"{k}: {v}" for k, v in q.criteria.items())
                qlist.append({
                    "id": q.qid,
                    "type": "choice",
                    "question": f"{q.instructions} ({desc})",
                    "options": list(q.criteria.keys()),
                })
            elif q.qtype == "score":
                if not isinstance(q.criteria, list) or not q.criteria:
                    raise ValueError(f"Score question '{q.qid}' requires non-empty list criteria")
                qlist.append({
                    "id": q.qid,
                    "type": "score",
                    "question": q.instructions,
                    "levels": list(q.criteria),
                })
            else:
                raise ValueError(f"Unsupported question type: {q.qtype}")

        return {"model": model, "input": bundle.context, "questions": qlist}

    def parse_response(self, body: dict[str, Any], bundle: DecisionBundle) -> CanonicalResponse:
        answers_raw = body.get("answers")
        by_id: dict[str, dict[str, Any]] = {}
        answers_list: list[Any] = []
        if isinstance(answers_raw, dict):
            by_id = {str(k): v for k, v in answers_raw.items() if isinstance(v, dict)}
        elif isinstance(answers_raw, list):
            answers_list = answers_raw
            for a in answers_raw:
                if isinstance(a, dict):
                    key = a["id"] if a.get("id") is not None else a.get("name")
                    if key is not None:
                        by_id[str(key)] = a
        else:
            raise ValueError(f"Expected 'answers' dict (or list) in /v1/decisions response, got: {type(answers_raw)}")

        probs_out: dict[str, dict[str, float]] = {}

        for idx, q in enumerate(bundle.questions):
            ans = by_id.get(q.qid)
            if ans is None and idx < len(answers_list) and isinstance(answers_list[idx], dict):
                cand = answers_list[idx]
                cand_key = cand["id"] if cand.get("id") is not None else cand.get("name")
                if cand_key is None:
                    ans = cand
            if not isinstance(ans, dict):
                raise KeyError(f"Missing answer for question '{q.qid}' in /v1/decisions response")

            atype = str(ans.get("type", q.qtype)).lower()
            if atype in ("yes_no", "predicate", "noul"):
                if "probabilities" in ans and isinstance(ans["probabilities"], dict):
                    raw_p = {str(k).lower(): float(v) for k, v in ans["probabilities"].items()}
                    if set(raw_p.keys()) == {"yes", "no"}:
                        mapped = {"true": raw_p["yes"], "false": raw_p["no"]}
                    else:
                        mapped = raw_p
                    probs_out[q.qid] = _validate_probs(q.qid, mapped, expected_keys={"false", "true"})
                elif "probability" in ans:
                    p_true = float(ans["probability"])
                    if not math.isfinite(p_true) or p_true < -1e-4 or p_true > 1.0 + 1e-4:
                        raise ValueError(f"Non-finite or out-of-range probability for {q.qid}: {p_true}")
                    p_true = min(1.0, max(0.0, p_true))
                    probs_out[q.qid] = _validate_probs(
                        q.qid, {"false": 1.0 - p_true, "true": p_true}, expected_keys={"false", "true"}
                    )
                else:
                    raise ValueError(f"Unrecognized /v1/decisions yes_no answer for '{q.qid}': {ans}")
            elif "probabilities" in ans and isinstance(ans["probabilities"], dict):
                raw_probs = ans["probabilities"]
                expected_keys: set[str] | None = None
                if q.qtype == "choice" and isinstance(q.criteria, dict):
                    expected_keys = set(q.criteria.keys())
                elif q.qtype == "score" and isinstance(q.criteria, list):
                    expected_keys = {str(i) for i in range(len(q.criteria))}
                    # Support SGLang servers returning probabilities keyed by level label strings
                    if set(raw_probs.keys()) == set(q.criteria):
                        raw_probs = {str(i): raw_probs[lvl] for i, lvl in enumerate(q.criteria)}
                probs_out[q.qid] = _validate_probs(q.qid, raw_probs, expected_keys=expected_keys)
            else:
                raise ValueError(f"Unrecognized /v1/decisions answer structure for '{q.qid}': {ans}")

        usage = body.get("usage") or {}
        return CanonicalResponse(
            probabilities=probs_out,
            input_tokens=usage.get("input_tokens") if usage.get("input_tokens") is not None else usage.get("prompt_tokens"),
            output_tokens=int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0),
            raw=body,
        )
