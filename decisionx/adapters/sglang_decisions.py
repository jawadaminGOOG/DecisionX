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
        qlist: list[dict[str, Any]] = []
        for q in bundle.questions:
            if q.qtype == "noul":
                qlist.append({
                    "name": q.qid,
                    "type": "predicate",
                    "instructions": q.instructions,
                })
            elif q.qtype == "choice":
                if not isinstance(q.criteria, dict) or not q.criteria:
                    raise ValueError(f"Choice question '{q.qid}' requires non-empty dict criteria")
                # Include option descriptions in instructions for parity with System-One
                desc = "; ".join(f"{k}: {v}" for k, v in q.criteria.items())
                qlist.append({
                    "name": q.qid,
                    "type": "choice",
                    "options": list(q.criteria.keys()),
                    "instructions": f"{q.instructions} ({desc})",
                })
            elif q.qtype == "score":
                if not isinstance(q.criteria, list) or not q.criteria:
                    raise ValueError(f"Score question '{q.qid}' requires non-empty list criteria")
                labels = [str(i) for i in range(len(q.criteria))]
                desc = "; ".join(f"{i}: {v}" for i, v in enumerate(q.criteria))
                qlist.append({
                    "name": q.qid,
                    "type": "choice",
                    "options": labels,
                    "instructions": f"{q.instructions} ({desc})",
                })
            else:
                raise ValueError(f"Unsupported question type: {q.qtype}")

        return {"model": model, "input": bundle.context, "questions": qlist}

    def parse_response(self, body: dict[str, Any], bundle: DecisionBundle) -> CanonicalResponse:
        answers_list = body.get("answers")
        if not isinstance(answers_list, list):
            raise ValueError(f"Expected 'answers' list in /v1/decisions response, got: {type(answers_list)}")

        by_name = {a.get("name"): a for a in answers_list if isinstance(a, dict) and "name" in a}
        probs_out: dict[str, dict[str, float]] = {}

        for idx, q in enumerate(bundle.questions):
            ans = by_name.get(q.qid)
            if ans is None and idx < len(answers_list):
                ans = answers_list[idx]
            if not isinstance(ans, dict):
                raise KeyError(f"Missing answer for question '{q.qid}' in /v1/decisions response")

            atype = ans.get("type", "")
            if atype in ("predicate", "yes_no", "noul") and "probability" in ans:
                p_true = float(ans["probability"])
                if not math.isfinite(p_true):
                    raise ValueError(f"Non-finite probability for {q.qid}: {p_true}")
                probs_out[q.qid] = _validate_probs(q.qid, {"false": 1.0 - p_true, "true": p_true})
            elif "probabilities" in ans and isinstance(ans["probabilities"], dict):
                expected_keys: set[str] | None = None
                if q.qtype == "choice" and isinstance(q.criteria, dict):
                    expected_keys = set(q.criteria.keys())
                elif q.qtype == "score" and isinstance(q.criteria, list):
                    expected_keys = {str(i) for i in range(len(q.criteria))}
                probs_out[q.qid] = _validate_probs(q.qid, ans["probabilities"], expected_keys=expected_keys)
            else:
                raise ValueError(f"Unrecognized /v1/decisions answer structure for '{q.qid}': {ans}")

        usage = body.get("usage") or {}
        return CanonicalResponse(
            probabilities=probs_out,
            input_tokens=usage.get("input_tokens"),
            output_tokens=int(usage.get("output_tokens", 0) or 0),
            raw=body,
        )
