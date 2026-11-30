"""Unit tests for System-One (/v1/systemone) and SGLang (/v1/decisions) wire adapters and schema."""
from __future__ import annotations

import pytest

from decisionx.adapters import SGLangDecisionsAdapter, SystemOneAdapter, get_adapter
from decisionx.schema import DecisionXResult
from decisionx.workloads import WORKLOADS, generate_workload_bundles, resolve_workload


def test_workload_definitions_match_rfc():
    w1 = resolve_workload("W1")
    assert w1.workload_id == "W1-inline-triage"
    assert w1.context_tokens == 1024
    assert w1.num_questions == 5
    assert w1.noul_count + w1.choice_count + w1.score_count == 5

    w2 = resolve_workload("policy-audit")
    assert w2.workload_id == "W2-policy-audit"
    assert w2.context_tokens == 4096
    assert w2.num_questions == 15

    w3 = resolve_workload("16k_20q")
    assert w3.workload_id == "W3-long-doc-eval"
    assert w3.context_tokens == 16384
    assert w3.num_questions == 20


def test_deterministic_zero_reuse_bundles():
    b1 = generate_workload_bundles("W1", num_requests=4, seed=42)
    b2 = generate_workload_bundles("W1", num_requests=4, seed=42)
    assert [x.context for x in b1] == [x.context for x in b2]
    # Zero cross-request prefix reuse: every record has a distinct leading header
    assert len({x.context[:80] for x in b1}) == 4


def test_systemone_adapter_roundtrip():
    adapter = get_adapter("systemone")
    assert isinstance(adapter, SystemOneAdapter)
    assert adapter.resolve_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1/systemone"
    assert adapter.resolve_url("http://127.0.0.1:8000/v1/systemone") == "http://127.0.0.1:8000/v1/systemone"

    bundle = generate_workload_bundles("W2", num_requests=1, seed=7)[0]
    payload = adapter.build_payload("jaredpalmer/kev-27b", bundle)
    assert payload["model"] == "jaredpalmer/kev-27b"
    assert isinstance(payload["questions"], dict)
    assert len(payload["questions"]) == 15

    # Verify native Flide/TypeSafe criteria types: dict for choice, list for score
    for q in bundle.questions:
        wire_q = payload["questions"][q.qid]
        if q.qtype == "choice":
            assert isinstance(wire_q["criteria"], dict)
        elif q.qtype == "score":
            assert isinstance(wire_q["criteria"], list)

    # Construct standard SystemOneResponse matching flide/api/schema.py
    answers = {}
    for q in bundle.questions:
        if q.qtype == "noul":
            answers[q.qid] = {"type": "noul", "noul": 0.8}
        elif q.qtype == "choice":
            keys = list(q.criteria.keys())
            probs = {k: (0.7 if i == 0 else 0.3 / (len(keys) - 1)) for i, k in enumerate(keys)}
            answers[q.qid] = {"type": "choice", "choice": keys[0], "probabilities": probs, "confidence": 0.7}
        else:
            probs = {str(i): (0.6 if i == 0 else 0.4 / (len(q.criteria) - 1)) for i in range(len(q.criteria))}
            answers[q.qid] = {"type": "score", "score": 1.0, "legend": {}, "probabilities": probs, "confidence": 0.6}

    parsed = adapter.parse_response({"model": "jaredpalmer/kev-27b", "answers": answers, "usage": {"input_tokens": 4100, "output_tokens": 0}}, bundle)
    assert len(parsed.probabilities) == 15
    assert parsed.output_tokens == 0
    assert parsed.probabilities["noul_00"]["true"] == pytest.approx(0.8)
    assert parsed.probabilities["noul_00"]["false"] == pytest.approx(0.2)


def test_sglang_decisions_adapter_roundtrip():
    adapter = get_adapter("sglang-decisions")
    assert isinstance(adapter, SGLangDecisionsAdapter)
    assert adapter.resolve_url("http://127.0.0.1:30000") == "http://127.0.0.1:30000/v1/decisions"

    bundle = generate_workload_bundles("W1", num_requests=1, seed=9)[0]
    payload = adapter.build_payload("OmniJev/OneJev1.6-4B", bundle)
    assert isinstance(payload["questions"], list)
    assert len(payload["questions"]) == 5
    assert payload["questions"][0]["type"] == "predicate"

    wire_answers = []
    for q in bundle.questions:
        if q.qtype == "noul":
            wire_answers.append({"type": "predicate", "name": q.qid, "probability": 0.91})
        else:
            keys = list(q.criteria.keys())
            probs = {k: 1.0 / len(keys) for k in keys}
            wire_answers.append({"type": "choice", "name": q.qid, "selected": keys[0], "probabilities": probs})

    parsed = adapter.parse_response({"answers": wire_answers, "usage": {"input_tokens": 1050, "output_tokens": 0}}, bundle)
    assert len(parsed.probabilities) == 5
    assert parsed.probabilities["noul_00"]["true"] == pytest.approx(0.91)

    # Reject mismatched choice option keys on /v1/decisions too
    from decisionx.adapters.base import CanonicalQuestion, DecisionBundle
    cb = DecisionBundle(
        bundle_id="sg_choice",
        context="ctx",
        questions=[CanonicalQuestion("c1", "choice", "pick", criteria={"a": "A", "b": "B"})],
    )
    with pytest.raises(ValueError, match="Option key mismatch"):
        adapter.parse_response(
            {"answers": [{"type": "choice", "name": "c1", "probabilities": {"a": 0.5, "wrong": 0.5}}]},
            cb,
        )


def test_nonfinite_probability_rejected():
    from decisionx.adapters.base import CanonicalQuestion, DecisionBundle

    adapter = SystemOneAdapter()
    bundle = generate_workload_bundles("W1", num_requests=1, seed=1)[0]
    bad = {"answers": {bundle.questions[0].qid: {"type": "noul", "noul": float("nan")}}}
    with pytest.raises(ValueError, match="Non-finite"):
        adapter.parse_response(bad, bundle)

    choice_bundle = DecisionBundle(
        bundle_id="b2",
        context="x",
        questions=[CanonicalQuestion("c1", "choice", "pick", criteria={"a": "A", "b": "B"})],
    )
    with pytest.raises(ValueError, match="sums to"):
        adapter.parse_response(
            {"answers": {"c1": {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.9}, "confidence": 0.9}}},
            choice_bundle,
        )
    with pytest.raises(ValueError, match="Option key mismatch"):
        adapter.parse_response(
            {"answers": {"c1": {"type": "choice", "choice": "a", "probabilities": {"a": 0.5, "wrong": 0.5}, "confidence": 0.5}}},
            choice_bundle,
        )


def test_json_schema_generation():
    schema = DecisionXResult.model_json_schema()
    assert schema["title"] == "DecisionXResult"
    assert "hardware" in schema["properties"]
    assert "gates" in schema["properties"]
