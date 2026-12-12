"""Canonical DecisionX workload shapes (W1-W7) and deterministic public-corpus payload builders."""
from __future__ import annotations

import base64
import hashlib
import io
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal

from .adapters.base import CanonicalQuestion, DecisionBundle

WorkloadId = Literal[
    "W1-inline-triage",
    "W2-policy-audit",
    "W3-long-doc-eval",
    "W4-shared-rubric-burst",
    "W5-agent-loop-edits",
    "W6-multimodal-gui-agent",
    "W7-multi-rubric-soak",
]


@dataclass(frozen=True)
class WorkloadDefinition:
    workload_id: WorkloadId
    short_name: str
    display_name: str
    context_tokens: int
    num_questions: int
    noul_count: int
    choice_count: int
    score_count: int
    shared_prefix_tokens: int = 0


WORKLOADS: dict[str, WorkloadDefinition] = {
    "W1-inline-triage": WorkloadDefinition(
        workload_id="W1-inline-triage",
        short_name="W1",
        display_name="Inline Triage (1k Context · 5 Decisions)",
        context_tokens=1024,
        num_questions=5,
        noul_count=3,
        choice_count=2,
        score_count=0,
    ),
    "W2-policy-audit": WorkloadDefinition(
        workload_id="W2-policy-audit",
        short_name="W2",
        display_name="Multi-Rule Policy Audit (4k Context · 15 Decisions)",
        context_tokens=4096,
        num_questions=15,
        noul_count=8,
        choice_count=5,
        score_count=2,
    ),
    "W3-long-doc-eval": WorkloadDefinition(
        workload_id="W3-long-doc-eval",
        short_name="W3",
        display_name="Long-Document Evaluation (16k Context · 20 Decisions)",
        context_tokens=16384,
        num_questions=20,
        noul_count=10,
        choice_count=6,
        score_count=4,
    ),
    "W4-shared-rubric-burst": WorkloadDefinition(
        workload_id="W4-shared-rubric-burst",
        short_name="W4",
        display_name="Shared-Rubric Burst (4k Rubric + 1k Doc · 5 Decisions)",
        context_tokens=5120,
        num_questions=5,
        noul_count=3,
        choice_count=2,
        score_count=0,
        shared_prefix_tokens=4096,
    ),
    "W5-agent-loop-edits": WorkloadDefinition(
        workload_id="W5-agent-loop-edits",
        short_name="W5",
        display_name="Agent Loop + Mid-Doc Edits (4k→8k · 5 Decisions)",
        context_tokens=4096,
        num_questions=5,
        noul_count=3,
        choice_count=2,
        score_count=0,
    ),
    "W6-multimodal-gui-agent": WorkloadDefinition(
        workload_id="W6-multimodal-gui-agent",
        short_name="W6",
        display_name="Multimodal GUI Agent (Screenshots · 5 Decisions)",
        context_tokens=1024,
        num_questions=5,
        noul_count=3,
        choice_count=2,
        score_count=0,
    ),
    "W7-multi-rubric-soak": WorkloadDefinition(
        workload_id="W7-multi-rubric-soak",
        short_name="W7",
        display_name="Multi-Rubric Soak (16×6.75k + 384 · 5 Decisions)",
        context_tokens=7296,
        num_questions=5,
        noul_count=3,
        choice_count=2,
        score_count=0,
        shared_prefix_tokens=6912,
    ),
}

WORKLOAD_ALIASES: dict[str, str] = {
    "w1": "W1-inline-triage",
    "W1": "W1-inline-triage",
    "1k_5q": "W1-inline-triage",
    "inline-triage": "W1-inline-triage",
    "w2": "W2-policy-audit",
    "W2": "W2-policy-audit",
    "4k_15q": "W2-policy-audit",
    "policy-audit": "W2-policy-audit",
    "w3": "W3-long-doc-eval",
    "W3": "W3-long-doc-eval",
    "16k_20q": "W3-long-doc-eval",
    "long-doc-eval": "W3-long-doc-eval",
    "w4": "W4-shared-rubric-burst",
    "W4": "W4-shared-rubric-burst",
    "shared-rubric-burst": "W4-shared-rubric-burst",
    "w5": "W5-agent-loop-edits",
    "W5": "W5-agent-loop-edits",
    "agent-loop-edits": "W5-agent-loop-edits",
    "w6": "W6-multimodal-gui-agent",
    "W6": "W6-multimodal-gui-agent",
    "multimodal-gui-agent": "W6-multimodal-gui-agent",
    "w7": "W7-multi-rubric-soak",
    "W7": "W7-multi-rubric-soak",
    "multi-rubric-soak": "W7-multi-rubric-soak",
}


WORKLOAD_SUITES: dict[str, tuple[WorkloadId, ...]] = {
    "core": ("W1-inline-triage", "W2-policy-audit", "W3-long-doc-eval"),
    "focused": ("W1-inline-triage", "W2-policy-audit", "W7-multi-rubric-soak"),
    "full-text": (
        "W1-inline-triage",
        "W2-policy-audit",
        "W3-long-doc-eval",
        "W4-shared-rubric-burst",
        "W5-agent-loop-edits",
        "W7-multi-rubric-soak",
    ),
    "full": (
        "W1-inline-triage",
        "W2-policy-audit",
        "W3-long-doc-eval",
        "W4-shared-rubric-burst",
        "W5-agent-loop-edits",
        "W6-multimodal-gui-agent",
        "W7-multi-rubric-soak",
    ),
}


def resolve_workload(name: str) -> WorkloadDefinition:
    key = WORKLOAD_ALIASES.get(name, name)
    if key not in WORKLOADS:
        raise ValueError(f"Unknown workload '{name}'. Supported: {list(WORKLOADS)} (or W1..W7)")
    return WORKLOADS[key]


def expand_workloads(names: Iterable[str]) -> list[WorkloadId]:
    """Expand workload suite presets and aliases into deduplicated canonical WorkloadIds in order."""
    if isinstance(names, str):
        raise TypeError("expand_workloads expects an iterable of workload names, not a bare str")
    expanded: list[WorkloadId] = []
    seen: set[WorkloadId] = set()
    for raw in names:
        key = raw.strip()
        if not key:
            raise ValueError("Workload name must be non-empty")
        suite = WORKLOAD_SUITES.get(key.lower())
        items: tuple[WorkloadId, ...] = suite if suite is not None else (resolve_workload(key).workload_id,)
        for wid in items:
            if wid not in seen:
                seen.add(wid)
                expanded.append(wid)
    return expanded


# Diverse public-domain-style prose paragraphs covering infrastructure, security, finance,
# software engineering, legal compliance, and operations so token entropy reflects real prose
# even when running fully offline without downloading external Hugging Face dataset shards.
_BUILTIN_PUBLIC_PARAGRAPHS: tuple[str, ...] = (
    (
        "During the quarterly infrastructure reliability review, the platform engineering team examined "
        "regional failover telemetry across three availability zones. Replication lag between primary "
        "storage shards and read replicas remained below twelve milliseconds under peak checkout traffic, "
        "though background compaction temporarily elevated tail disk queue depth on storage node fourteen."
    ),
    (
        "The compliance working group updated vendor data-handling procedures to clarify retention "
        "boundaries for diagnostic traces containing account identifiers. Any export destined for "
        "third-party analytics must strip direct personal identifiers prior to leaving the regional "
        "boundary and record an immutable approval reference in the change management ledger."
    ),
    (
        "In the recent release candidate for the payment gateway, retry policies were revised to apply "
        "exponential backoff with jitter on upstream timeout responses while failing fast on validation "
        "errors. Integration tests verified idempotency keys across duplicate webhook deliveries and "
        "confirmed no double-settlement occurred during simulated network partitions."
    ),
    (
        "Security operations investigated an automated credential-rotation alert triggered shortly after "
        "midnight UTC. Audit logs showed a scheduled deployment pipeline refreshed short-lived workload "
        "certificates using the approved identity provider, with matching cryptographic signatures and "
        "zero unexpected outbound connections from build runners."
    ),
    (
        "Customer support escalation summaries from the past week highlighted confusion around billing "
        "proration when teams upgrade mid-cycle from standard seats to enterprise audit tiers. Several "
        "administrators requested clearer line-item invoices distinguishing compute reservations from "
        "variable egress charges."
    ),
    (
        "Architecture design notes for the distributed search cluster compared lexical inverted indexes "
        "against hybrid dense-sparse retrieval pipelines. Benchmarks indicated that pre-filtering by "
        "tenant namespace and document freshness cut candidate evaluation volume by seventy percent "
        "without reducing recall on multi-clause compliance queries."
    ),
    (
        "A post-incident review of Tuesday's regional API slowdown traced root cause to an unindexed "
        "migration script that acquired long-lived table locks during business hours. Remediation items "
        "include enforcing online schema checks in continuous integration, automated lock-timeout guards, "
        "and canary verification before production rollout."
    ),
    (
        "Supply-chain forecasting analysts reconciled warehouse shipment manifests with customs clearance "
        "notices across four maritime ports. Weather delays along the northern corridor pushed delivery "
        "estimates back by thirty-six hours, prompting automated rerouting of high-priority medical "
        "inventory to air freight carriers."
    ),
    (
        "The open-source compiler subcommittee evaluated memory-layout optimizations for sparse grouped "
        "matrix multiplications on wide vector accelerators. Aligning tile boundaries to hardware cache "
        "lines reduced padding waste and improved effective memory bandwidth utilization on irregular "
        "batch distributions."
    ),
    (
        "Legal counsel reviewed draft service-level exhibits for a multi-year cloud hosting agreement, "
        "focusing on incident notification windows, sub-processor disclosure timelines, and mutual "
        "indemnification caps. Redlines requested explicit definitions for scheduled maintenance "
        "exclusions and third-party network outages."
    ),
    (
        "Observability engineers consolidated Prometheus scrape targets and OpenTelemetry span collectors "
        "to curb cardinality growth from ephemeral batch workers. Dropping unbounded request identifiers "
        "from metric labels reduced time-series memory footprint by half while preserving p95 and p99 "
        "latency histograms per service route."
    ),
    (
        "Research notes on calibrated decision systems emphasized the distinction between classification "
        "accuracy and probability reliability. A model that scores ninety-two percent accuracy can still "
        "cause downstream automation failures if its high-confidence predictions are overconfident on "
        "out-of-distribution inputs."
    ),
)


_NOUL_TEMPLATES: tuple[str, ...] = (
    "Does this passage describe an active or unresolved production reliability incident?",
    "Does the text mention any security, authentication, or access-control concern?",
    "Does this document reference compliance, privacy, legal, or data-retention obligations?",
    "Is there an explicit customer-facing billing, contract, or service-level issue discussed?",
    "Does the passage recommend or record a concrete engineering remediation action?",
    "Are database schema migrations, storage shards, or replication delays mentioned?",
    "Does this text contain evidence of unauthorized data egress or policy violation?",
    "Is automated retry, failover, or rerouting logic discussed in this context?",
    "Does the passage describe performance benchmarking, latency histograms, or hardware utilization?",
    "Does this text require immediate human escalation rather than routine logging?",
)

_CHOICE_TEMPLATES: tuple[tuple[str, dict[str, str]], ...] = (
    (
        "Select the primary operational domain represented by this passage.",
        {
            "infrastructure": "Cloud infrastructure, storage, networking, or reliability",
            "security": "Security operations, IAM, credentials, or data protection",
            "compliance": "Legal, privacy, audit, or regulatory governance",
            "product_ops": "Billing, support, supply chain, or customer workflows",
        },
    ),
    (
        "Choose the most appropriate automated routing queue for this record.",
        {
            "archive": "Informational record; store without alert",
            "triage": "Route to standard analyst review queue",
            "eng_oncall": "Assign to platform engineering on-call",
            "sec_urgent": "Escalate immediately to security response",
        },
    ),
    (
        "Classify the urgency level implied by the events described.",
        {
            "none": "No urgency; routine background documentation",
            "low": "Track in weekly planning or backlog",
            "medium": "Action needed within current business day",
            "high": "Time-sensitive operational or risk event",
        },
    ),
    (
        "Identify the dominant tone and intent of the document.",
        {
            "retrospective": "Post-incident review or historical summary",
            "policy": "Rules, guidelines, or contractual requirements",
            "telemetry": "Live operational status, metrics, or alert",
            "design": "Technical architecture or research notes",
        },
    ),
    (
        "Select the primary stakeholder group that owns follow-up actions.",
        {
            "platform": "SRE and distributed systems engineering",
            "security_legal": "Security, privacy, and legal counsel",
            "finance_ops": "Billing, procurement, and operations",
            "research": "ML systems and compiler engineering",
        },
    ),
    (
        "Determine the recommended automation action for this bundle.",
        {
            "allow": "Approve automatically without intervention",
            "annotate": "Attach metadata tags and continue pipeline",
            "hold": "Pause automated rollout pending verification",
            "block": "Halt execution and notify reviewer",
        },
    ),
)

_SCORE_TEMPLATES: tuple[tuple[str, list[str]], ...] = (
    (
        "Rate the operational risk severity described in this passage.",
        ["1 - Minimal risk", "2 - Low risk", "3 - Moderate risk", "4 - High risk", "5 - Critical risk"],
    ),
    (
        "Rate the technical specificity and actionability of the passage.",
        ["1 - Vague", "2 - General", "3 - Moderately specific", "4 - Detailed", "5 - Directly actionable"],
    ),
    (
        "Score the urgency of human review required for this context.",
        ["1 - None", "2 - Routine", "3 - Same week", "4 - Same day", "5 - Immediate"],
    ),
    (
        "Rate the likelihood of customer-visible impact based on the text.",
        ["1 - Unlikely", "2 - Low", "3 - Possible", "4 - Likely", "5 - Confirmed impact"],
    ),
)


_TOKENS_PER_WORD_ESTIMATE = 1.33
_OVERSAMPLE_FACTOR = 1.5


def resolve_hf_dataset_revision(repo_id: str) -> str | None:
    """Best-effort lookup of the current Hugging Face dataset commit SHA (returns None if offline)."""
    try:
        from huggingface_hub import HfApi

        sha = HfApi().dataset_info(repo_id).sha
        return str(sha) if sha else None
    except Exception:
        return None


class PublicCorpusProvider:
    """Loads public real-text passages from Hugging Face datasets or built-in public-domain prose."""

    def __init__(
        self,
        corpus_source: str = "builtin-public-prose",
        tokenizer_name: str | None = None,
        max_docs: int = 256,
        corpus_revision: str | None = None,
    ) -> None:
        base_source = corpus_source
        resolved_rev = corpus_revision
        if "@" in corpus_source and corpus_source != "builtin-public-prose":
            base_source, inline_rev = corpus_source.rsplit("@", 1)
            if resolved_rev is None and inline_rev.strip():
                resolved_rev = inline_rev.strip()
        self.corpus_source = base_source
        self.corpus_revision = resolved_rev
        self.tokenizer_name = tokenizer_name
        self.paragraphs: list[str] = list(_BUILTIN_PUBLIC_PARAGRAPHS)
        self._encode: Callable[[str], list[int]] | None = None
        self._decode: Callable[[list[int]], str] | None = None

        if self.corpus_source != "builtin-public-prose":
            if self.corpus_revision is None:
                self.corpus_revision = resolve_hf_dataset_revision(self.corpus_source.split(":", 1)[0])
            self.paragraphs = self._load_hf_corpus(
                self.corpus_source, max_docs=max_docs, revision=self.corpus_revision
            )

        if tokenizer_name:
            loaded = False
            try:
                from pathlib import Path
                from tokenizers import Tokenizer

                tok_json = Path(tokenizer_name) / "tokenizer.json"
                if tok_json.is_file():
                    fast_tok = Tokenizer.from_file(str(tok_json))
                    self._encode = lambda s, _t=fast_tok: _t.encode(s, add_special_tokens=False).ids
                    self._decode = lambda ids, _t=fast_tok: _t.decode(ids, skip_special_tokens=True)
                    loaded = True
            except Exception:
                loaded = False
            if not loaded:
                try:
                    from transformers import AutoTokenizer

                    tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
                    self._encode = lambda s: tok.encode(s, add_special_tokens=False)
                    self._decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
                except Exception:
                    self._encode = None
                    self._decode = None

    @property
    def exact_tokenization(self) -> bool:
        """True if contexts are tokenized and sliced with an actual loaded tokenizer."""
        return self._encode is not None and self._decode is not None

    @staticmethod
    def _load_hf_corpus(
        corpus_source: str,
        max_docs: int = 256,
        revision: str | None = None,
    ) -> list[str]:
        from datasets import load_dataset

        # Format: "repo_id[@rev]" or "repo_id:config_name[@rev]" (e.g., "HuggingFaceFW/fineweb-edu:sample-10BT")
        src = corpus_source
        rev = revision
        if "@" in src:
            src, inline_rev = src.rsplit("@", 1)
            if rev is None and inline_rev.strip():
                rev = inline_rev.strip()

        if rev is None:
            rev = resolve_hf_dataset_revision(src.split(":", 1)[0])

        load_kwargs: dict[str, object] = {"split": "train", "streaming": True}
        if rev is not None:
            load_kwargs["revision"] = rev

        if ":" in src:
            repo_id, config_name = src.split(":", 1)
            ds = load_dataset(repo_id, config_name, **load_kwargs)
        else:
            ds = load_dataset(src, **load_kwargs)
        docs: list[str] = []
        for row in ds:
            text = (row.get("text") or row.get("content") or "").strip()
            if len(text) >= 200:
                docs.append(text)
            if len(docs) >= max_docs:
                break
        if not docs:
            raise RuntimeError(f"Loaded 0 usable text documents from Hugging Face corpus '{corpus_source}'")
        return docs

    def build_context(self, target_tokens: int, seed: int, request_idx: int) -> str:
        """Build a unique, deterministic context sliced to ~target_tokens (exact if tokenizer loaded)."""
        rng = random.Random(seed * 1_000_003 + request_idx * 97_531)
        header = f"[Record {request_idx:05d} | Hash {hashlib.sha256(f'{seed}:{request_idx}'.encode()).hexdigest()[:12]}]\n"
        chunks = [header]
        # Unified ~1.33 tokens/word estimate with explicit oversampling factor to avoid O(N^2) re-tokenization
        approx_words_needed = int((target_tokens / _TOKENS_PER_WORD_ESTIMATE) * _OVERSAMPLE_FACTOR) + 64
        word_count = len(header.split())
        para_idx = rng.randrange(len(self.paragraphs))
        while word_count < approx_words_needed:
            p = self.paragraphs[para_idx % len(self.paragraphs)]
            # Vary subtle record markers so every request has 0% cross-request prefix reuse
            if len(chunks) == 1:
                p = f"Session {seed}-{request_idx}: {p}"
            chunks.append(p)
            word_count += len(p.split())
            para_idx = rng.randrange(len(self.paragraphs))

        joined = "\n\n".join(chunks)
        if self._encode is not None and self._decode is not None:
            ids = self._encode(joined)
            while len(ids) < target_tokens:
                extra = self.paragraphs[rng.randrange(len(self.paragraphs))]
                joined = f"{joined}\n\n{extra}"
                ids = self._encode(joined)
            return self._decode(ids[:target_tokens])

        # Deterministic word-level slice calibrated to the same _TOKENS_PER_WORD_ESTIMATE when offline
        words = joined.split()
        target_words = max(16, int(round(target_tokens / _TOKENS_PER_WORD_ESTIMATE)))
        return " ".join(words[:target_words])


def build_questions(defn: WorkloadDefinition) -> list[CanonicalQuestion]:
    questions: list[CanonicalQuestion] = []
    for i in range(defn.noul_count):
        instr = _NOUL_TEMPLATES[i % len(_NOUL_TEMPLATES)]
        questions.append(
            CanonicalQuestion(
                qid=f"noul_{i:02d}",
                qtype="noul",
                instructions=f"[Rule N{i + 1}] {instr}",
                criteria={"true": "Yes, clearly supported by the context", "false": "No, not supported"},
            )
        )
    for i in range(defn.choice_count):
        instr, crit = _CHOICE_TEMPLATES[i % len(_CHOICE_TEMPLATES)]
        questions.append(
            CanonicalQuestion(
                qid=f"choice_{i:02d}",
                qtype="choice",
                instructions=f"[Rule C{i + 1}] {instr}",
                criteria=dict(crit),
            )
        )
    for i in range(defn.score_count):
        instr, levels = _SCORE_TEMPLATES[i % len(_SCORE_TEMPLATES)]
        questions.append(
            CanonicalQuestion(
                qid=f"score_{i:02d}",
                qtype="score",
                instructions=f"[Rule S{i + 1}] {instr}",
                criteria=list(levels),
            )
        )
    return questions


def generate_shared_rubric_burst_bundles(
    num_groups: int = 1,
    group_size: int = 8,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    rubric_tokens: int = 4096,
    doc_tokens: int = 1024,
) -> list[DecisionBundle]:
    """W4: Generate groups of sibling documents sharing an identical rubric prefix + distinct tails."""
    defn = WORKLOADS["W4-shared-rubric-burst"]
    provider = corpus or PublicCorpusProvider()
    questions = build_questions(defn)
    bundles: list[DecisionBundle] = []
    for group_idx in range(num_groups):
        group_id = f"w4_g{group_idx:04d}"
        rubric_prefix = provider.build_context(
            rubric_tokens,
            seed=seed + 100_003,
            request_idx=group_idx,
        )
        for sibling_idx in range(group_size):
            doc_tail = provider.build_context(
                doc_tokens,
                seed=seed + 200_009 + group_idx * 1009,
                request_idx=sibling_idx,
            )
            ctx = f"{rubric_prefix}\n\n[Document {group_id}:{sibling_idx:02d}]\n{doc_tail}"
            bundles.append(
                DecisionBundle(
                    bundle_id=f"{group_id}_s{sibling_idx:02d}",
                    context=ctx,
                    questions=questions,
                    metadata={
                        "workload_id": defn.workload_id,
                        "context_tokens": rubric_tokens + doc_tokens,
                        "shared_prefix_tokens": rubric_tokens,
                        "doc_tokens": doc_tokens,
                        "group_id": group_id,
                        "sibling_idx": sibling_idx,
                        "group_size": group_size,
                        "rubric_prefix_chars": len(rubric_prefix),
                    },
                )
            )
    return bundles


def _non_aligned_offset(desired: int, upper_bound: int, alignment: int = 64) -> int:
    """Return a deterministic offset in (0, upper_bound) strictly not divisible by `alignment`."""
    lo = min(17, max(1, upper_bound // 4))
    hi = max(lo + 1, upper_bound - 32)
    off = max(lo, min(desired, hi))
    if off % alignment == 0:
        off = off + 13 if (off + 13) < upper_bound else max(1, off - 13)
    return off


def _apply_mid_doc_edit(
    text: str,
    edit_offset: int,
    edit_tag: str,
    provider: PublicCorpusProvider,
) -> tuple[str, int, int]:
    """Splice a deterministic edit at non-64-aligned `edit_offset`, preserving the exact byte prefix.

    Returns `(edited_text, edit_char_offset, actual_token_offset)` with both char/byte offset
    and token offset guaranteed not divisible by 64.
    """
    if provider._encode is not None and provider._decode is not None:
        ids = provider._encode(text)
        tok_off = _non_aligned_offset(edit_offset, len(ids))
        prefix_text = provider._decode(ids[:tok_off])
        if len(prefix_text) % 64 == 0 or len(prefix_text.encode("utf-8")) % 64 == 0:
            for delta in range(1, min(len(ids), 64)):
                found = False
                for cand in (tok_off + delta, tok_off - delta):
                    if 1 <= cand < len(ids) and cand % 64 != 0:
                        cand_prefix = provider._decode(ids[:cand])
                        if len(cand_prefix) % 64 != 0 and len(cand_prefix.encode("utf-8")) % 64 != 0:
                            tok_off = cand
                            prefix_text = cand_prefix
                            found = True
                            break
                if found:
                    break
        edit_str = f" [{edit_tag} amended_policy_state] "
        edit_ids = provider._encode(edit_str)
        suffix_start = min(len(ids), tok_off + max(1, len(edit_ids)))
        suffix_text = provider._decode(ids[suffix_start:])
        return f"{prefix_text}{edit_str}{suffix_text}", len(prefix_text), tok_off

    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if len(spans) < 16:
        c_pos = max(1, len(text) // 2)
        if c_pos % 64 == 0 or len(text[:c_pos].encode("utf-8")) % 64 == 0:
            c_pos = c_pos + 1 if (c_pos + 1) < len(text) else max(1, c_pos - 1)
        actual_tok_off = max(1, int(round(c_pos / 4.0)))
        if actual_tok_off % 64 == 0:
            actual_tok_off += 1
        return f"{text[:c_pos]} [{edit_tag} amended_policy_state] {text[c_pos:]}", c_pos, actual_tok_off

    approx_word_off = int(round(edit_offset / _TOKENS_PER_WORD_ESTIMATE))
    word_off = max(9, min(approx_word_off, len(spans) - 8))

    def _is_64_aligned(w: int) -> bool:
        c = spans[w][0]
        est_tok = int(round(w * _TOKENS_PER_WORD_ESTIMATE))
        return (
            (w % 64 == 0)
            or (c % 64 == 0)
            or (len(text[:c].encode("utf-8")) % 64 == 0)
            or (est_tok % 64 == 0)
        )

    if _is_64_aligned(word_off):
        for delta in range(1, max(len(spans), 64)):
            found = False
            for cand in (word_off + delta, word_off - delta):
                if 1 <= cand < len(spans) - 4 and not _is_64_aligned(cand):
                    word_off = cand
                    found = True
                    break
            if found:
                break

    c_start = spans[word_off][0]
    c_end = spans[min(len(spans) - 1, word_off + 2)][1]
    actual_tok_off = int(round(word_off * _TOKENS_PER_WORD_ESTIMATE))
    edited = f"{text[:c_start]}[{edit_tag} amended_policy_state]{text[c_end:]}"
    return edited, c_start, actual_tok_off


def generate_agent_loop_bundles(
    num_trajectories: int = 1,
    steps: int = 8,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    base_tokens: int = 4096,
    step_tokens: int = 512,
    include_edits: bool = True,
    include_sibling_probes: bool = True,
) -> list[DecisionBundle]:
    """W5: Growing agent trajectories (4096->8192, +512/step) + non-64-aligned mid-doc edits + sibling probes."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    defn = WORKLOADS["W5-agent-loop-edits"]
    provider = corpus or PublicCorpusProvider()
    questions = build_questions(defn)
    bundles: list[DecisionBundle] = []

    edit_after_a = min(2, steps - 1)
    edit_after_b = min(4, steps - 1) if steps >= 4 else None

    for traj_idx in range(num_trajectories):
        traj_id = f"w5_traj_{traj_idx:04d}"
        traj_seed = seed + 300_007 + traj_idx * 4099
        turn_idx = 0

        acc_ctx = provider.build_context(base_tokens, seed=traj_seed, request_idx=0)
        cur_tokens = base_tokens

        for step_idx in range(steps):
            if step_idx > 0:
                delta_chunk = provider.build_context(
                    step_tokens,
                    seed=traj_seed + 50_021,
                    request_idx=step_idx,
                )
                acc_ctx = f"{acc_ctx}\n\n[Agent Step {step_idx:02d}]\n{delta_chunk}"
                cur_tokens += step_tokens

            bundles.append(
                DecisionBundle(
                    bundle_id=f"{traj_id}_t{turn_idx:02d}_grow_s{step_idx:02d}",
                    context=acc_ctx,
                    questions=questions,
                    metadata={
                        "workload_id": defn.workload_id,
                        "trajectory_id": traj_id,
                        "turn_idx": turn_idx,
                        "step_idx": step_idx,
                        "turn_kind": "grow",
                        "edit_offset": None,
                        "context_tokens": cur_tokens,
                    },
                )
            )
            grow_turn_idx = turn_idx
            turn_idx += 1

            # Deterministic non-64-aligned mid-document edit #1 + sibling follow-up probe #1
            if step_idx == edit_after_a:
                if include_edits:
                    off_a = _non_aligned_offset(531 + traj_idx * 128, cur_tokens)
                    edited_ctx, c_start, actual_off_a = _apply_mid_doc_edit(
                        acc_ctx, off_a, f"EDIT_{traj_id}_A_{off_a}", provider
                    )
                    bundles.append(
                        DecisionBundle(
                            bundle_id=f"{traj_id}_t{turn_idx:02d}_edit_a",
                            context=edited_ctx,
                            questions=questions,
                            metadata={
                                "workload_id": defn.workload_id,
                                "trajectory_id": traj_id,
                                "turn_idx": turn_idx,
                                "turn_kind": "mid_doc_edit",
                                "edit_offset": actual_off_a,
                                "edit_char_offset": c_start,
                                "base_turn_idx": grow_turn_idx,
                                "context_tokens": cur_tokens,
                            },
                        )
                    )
                    turn_idx += 1

                if include_sibling_probes:
                    probe_chunk_a = provider.build_context(
                        step_tokens,
                        seed=traj_seed + 70_001,
                        request_idx=0,
                    )
                    probe_ctx_a = f"{acc_ctx}\n\n[Sibling Probe A]\n{probe_chunk_a}"
                    bundles.append(
                        DecisionBundle(
                            bundle_id=f"{traj_id}_t{turn_idx:02d}_probe_a",
                            context=probe_ctx_a,
                            questions=questions,
                            metadata={
                                "workload_id": defn.workload_id,
                                "trajectory_id": traj_id,
                                "turn_idx": turn_idx,
                                "turn_kind": "sibling_probe",
                                "edit_offset": None,
                                "parent_turn_idx": grow_turn_idx,
                                "sibling_idx": 0,
                                "context_tokens": cur_tokens + step_tokens,
                            },
                        )
                    )
                    turn_idx += 1

            # Deterministic non-64-aligned mid-document edit #2 deeper in the trajectory
            if include_edits and edit_after_b is not None and step_idx == edit_after_b:
                off_b = _non_aligned_offset(2077 + traj_idx * 128, cur_tokens)
                edited_ctx_b, c_start_b, actual_off_b = _apply_mid_doc_edit(
                    acc_ctx, off_b, f"EDIT_{traj_id}_B_{off_b}", provider
                )
                bundles.append(
                    DecisionBundle(
                        bundle_id=f"{traj_id}_t{turn_idx:02d}_edit_b",
                        context=edited_ctx_b,
                        questions=questions,
                        metadata={
                            "workload_id": defn.workload_id,
                            "trajectory_id": traj_id,
                            "turn_idx": turn_idx,
                            "turn_kind": "mid_doc_edit",
                            "edit_offset": actual_off_b,
                            "edit_char_offset": c_start_b,
                            "base_turn_idx": grow_turn_idx,
                            "context_tokens": cur_tokens,
                        },
                    )
                )
                turn_idx += 1

        # Final sibling follow-up probe extending final growing step (+512 -> 8192 for default 8 steps)
        if include_sibling_probes:
            final_parent_idx = grow_turn_idx
            probe_chunk_b = provider.build_context(
                step_tokens,
                seed=traj_seed + 70_001,
                request_idx=1,
            )
            probe_ctx_b = f"{acc_ctx}\n\n[Sibling Probe B]\n{probe_chunk_b}"
            bundles.append(
                DecisionBundle(
                    bundle_id=f"{traj_id}_t{turn_idx:02d}_probe_b",
                    context=probe_ctx_b,
                    questions=questions,
                    metadata={
                        "workload_id": defn.workload_id,
                        "trajectory_id": traj_id,
                        "turn_idx": turn_idx,
                        "turn_kind": "sibling_probe",
                        "edit_offset": None,
                        "parent_turn_idx": final_parent_idx,
                        "sibling_idx": 1,
                        "context_tokens": cur_tokens + step_tokens,
                    },
                )
            )
            turn_idx += 1

    return bundles


def _render_deterministic_png_b64(seed_val: int, width: int = 64, height: int = 64) -> tuple[str, str]:
    """Generate a deterministic small valid in-memory PNG screenshot (returns (b64_str, sha256_hex))."""
    from PIL import Image, ImageDraw

    rng = random.Random(seed_val)
    bg = (rng.randrange(20, 235), rng.randrange(20, 235), rng.randrange(20, 235))
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    header_col = (rng.randrange(10, 210), rng.randrange(10, 210), rng.randrange(10, 210))
    draw.rectangle([0, 0, width - 1, max(8, height // 6)], fill=header_col)
    for box_i in range(4):
        x0 = 3 + ((box_i * (width // 4)) % max(1, width - 12))
        y0 = max(10, height // 5) + rng.randrange(0, max(1, height // 2))
        x1 = min(width - 2, x0 + max(8, width // 5))
        y1 = min(height - 2, y0 + max(6, height // 6))
        fill = (rng.randrange(0, 255), rng.randrange(0, 255), rng.randrange(0, 255))
        draw.rectangle([x0, y0, x1, y1], fill=fill)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


def _png_media_item(b64_data: str) -> dict[str, Any]:
    return {"type": "image", "data": f"data:image/png;base64,{b64_data}"}


def generate_multimodal_gui_bundles(
    num_groups: int = 1,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    image_size: tuple[int, int] = (64, 64),
) -> list[DecisionBundle]:
    """W6: Offline multimodal GUI agent bundles with deterministic PIL PNGs and `<image:1>` placeholders.

    Each 8-bundle group covers:
    - 2 shared-screenshot audit bundles (identical screenshot + `<image:1>`, distinct audit tails)
    - 2 distinct-screenshot same-text bundles (byte-identical prompt text with `<image:1>`, distinct PNGs)
    - 4 multi-turn GUI agent sequence bundles (growing turns sharing earlier screenshots verbatim)
    """
    defn = WORKLOADS["W6-multimodal-gui-agent"]
    provider = corpus or PublicCorpusProvider()
    questions = build_questions(defn)
    width, height = image_size
    bundles: list[DecisionBundle] = []

    for group_idx in range(num_groups):
        group_id = f"w6_g{group_idx:04d}"
        base_seed = seed + 400_009 + group_idx * 8191

        # 1. Shared screenshot audits (identical screenshot, different audit follow-ups)
        shared_b64, shared_sha = _render_deterministic_png_b64(base_seed + 1, width=width, height=height)
        shared_preamble = provider.build_context(512, seed=base_seed + 10, request_idx=0)
        for audit_i in range(2):
            audit_tail = provider.build_context(512, seed=base_seed + 20, request_idx=audit_i)
            ctx = (
                f"[GUI Audit {group_id}] Screen capture: <image:1>\n"
                f"{shared_preamble}\n\n"
                f"[Audit Check {audit_i:02d}]\n{audit_tail}"
            )
            bundles.append(
                DecisionBundle(
                    bundle_id=f"{group_id}_shared_audit_{audit_i:02d}",
                    context=ctx,
                    questions=questions,
                    metadata={
                        "workload_id": defn.workload_id,
                        "group_id": group_id,
                        "scenario": "shared_screenshot_audit",
                        "image_sha256s": [shared_sha],
                        "context_tokens": defn.context_tokens,
                    },
                    media=[_png_media_item(shared_b64)],
                )
            )

        # 2. Distinct screenshots with byte-identical prompt text (catches text-only prefix-hash collisions)
        same_text_body = provider.build_context(defn.context_tokens, seed=base_seed + 30, request_idx=0)
        identical_prompt = f"[GUI Collision Check {group_id}] Inspect active viewport <image:1>\n{same_text_body}"
        for pair_i in range(2):
            img_b64, img_sha = _render_deterministic_png_b64(base_seed + 100 + pair_i, width=width, height=height)
            bundles.append(
                DecisionBundle(
                    bundle_id=f"{group_id}_distinct_img_{pair_i:02d}",
                    context=identical_prompt,
                    questions=questions,
                    metadata={
                        "workload_id": defn.workload_id,
                        "group_id": group_id,
                        "scenario": "distinct_screenshot_same_text",
                        "pair_id": f"{group_id}_same_text_pair",
                        "pair_idx": pair_i,
                        "image_sha256s": [img_sha],
                        "context_tokens": defn.context_tokens,
                    },
                    media=[_png_media_item(img_b64)],
                )
            )

        # 3. Multi-turn GUI agent screenshot sequence (4 turns sharing prefix text + prior screenshots)
        seq_media: list[dict[str, Any]] = []
        seq_shas: list[str] = []
        seq_ctx = ""
        gui_actions = (
            "Open settings dashboard and inspect security status",
            "Click access-control tab and review active API tokens",
            "Filter recent login alerts by external IP addresses",
            "Confirm remediation banner and verify audit export dialog",
        )
        for turn_i, action_desc in enumerate(gui_actions):
            frame_b64, frame_sha = _render_deterministic_png_b64(base_seed + 200 + turn_i, width=width, height=height)
            seq_media.append(_png_media_item(frame_b64))
            seq_shas.append(frame_sha)
            turn_chunk = provider.build_context(256, seed=base_seed + 300, request_idx=turn_i)
            turn_block = (
                f"[GUI Turn {turn_i:02d}] Screenshot <image:{turn_i + 1}> | Action: {action_desc}\n{turn_chunk}"
            )
            seq_ctx = turn_block if turn_i == 0 else f"{seq_ctx}\n\n{turn_block}"
            bundles.append(
                DecisionBundle(
                    bundle_id=f"{group_id}_gui_turn_{turn_i:02d}",
                    context=seq_ctx,
                    questions=questions,
                    metadata={
                        "workload_id": defn.workload_id,
                        "group_id": group_id,
                        "scenario": "multi_turn_gui_sequence",
                        "trajectory_id": f"{group_id}_gui_seq",
                        "turn_idx": turn_i,
                        "image_sha256s": list(seq_shas),
                        "context_tokens": 256 * (turn_i + 1),
                    },
                    media=list(seq_media),
                )
            )

    return bundles


W7_DEFAULT_NUM_RUBRICS = 16
W7_DEFAULT_BURST_SIZE = 8


def _generate_multi_rubric_soak_bundles(
    num_rubrics: int = W7_DEFAULT_NUM_RUBRICS,
    num_bursts: int = 48,
    burst_size: int = W7_DEFAULT_BURST_SIZE,
    schedule: Literal["round_robin", "zipf"] = "round_robin",
    zipf_alpha: float = 0.8,
    start_burst: int = 0,
    rubric_tokens: int = 6912,
    doc_tokens: int = 384,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
    rubric_cache: dict[int, str] | None = None,
) -> list[DecisionBundle]:
    """Internal W7 generator supporting a caller-owned `rubric_cache` across duration-gated refills."""
    if num_rubrics < 1:
        raise ValueError("num_rubrics must be >= 1")
    if num_bursts < 0:
        raise ValueError("num_bursts must be >= 0")
    if burst_size < 1:
        raise ValueError("burst_size must be >= 1")
    if start_burst < 0:
        raise ValueError("start_burst must be >= 0")
    if schedule not in ("round_robin", "zipf"):
        raise ValueError(f"Unsupported schedule '{schedule}'. Supported: round_robin, zipf")
    if not math.isfinite(zipf_alpha) or zipf_alpha <= 0.0:
        raise ValueError("zipf_alpha must be finite and > 0")
    if rubric_tokens < 1:
        raise ValueError("rubric_tokens must be >= 1")
    if doc_tokens < 1:
        raise ValueError("doc_tokens must be >= 1")
    if num_bursts == 0:
        return []

    defn = WORKLOADS["W7-multi-rubric-soak"]
    provider = corpus or PublicCorpusProvider()
    questions = build_questions(defn)
    total_bursts = start_burst + num_bursts

    if schedule == "round_robin":
        sched = [b % num_rubrics for b in range(start_burst, total_bursts)]
        seen_rubrics: set[int] = set(range(min(start_burst, num_rubrics)))
    else:
        rng = random.Random(seed + 500_009)
        weights = [(i + 1) ** (-zipf_alpha) for i in range(num_rubrics)]
        full_sched = rng.choices(range(num_rubrics), weights=weights, k=total_bursts)
        seen_rubrics = set(full_sched[:start_burst])
        sched = full_sched[start_burst:]

    cache = rubric_cache if rubric_cache is not None else {}
    bundles: list[DecisionBundle] = []

    for offset, r_idx in enumerate(sched):
        burst_idx = start_burst + offset
        is_first = r_idx not in seen_rubrics
        seen_rubrics.add(r_idx)

        rubric_prefix = cache.get(r_idx)
        if rubric_prefix is None:
            rubric_prefix = provider.build_context(
                rubric_tokens,
                seed=seed + 510_013,
                request_idx=r_idx,
            )
            cache[r_idx] = rubric_prefix

        group_id = f"w7_b{burst_idx:04d}_r{r_idx:02d}"
        rubric_id = f"w7_r{r_idx:02d}"
        pass_idx = burst_idx // num_rubrics
        for sibling_idx in range(burst_size):
            doc_tail = provider.build_context(
                doc_tokens,
                seed=seed + 600_011 + burst_idx * 1009,
                request_idx=sibling_idx,
            )
            ctx = f"{rubric_prefix}\n\n[Document {group_id}:{sibling_idx:02d}]\n{doc_tail}"
            bundles.append(
                DecisionBundle(
                    bundle_id=f"{group_id}_s{sibling_idx:02d}",
                    context=ctx,
                    questions=questions,
                    metadata={
                        "workload_id": defn.workload_id,
                        "context_tokens": rubric_tokens + doc_tokens,
                        "shared_prefix_tokens": rubric_tokens,
                        "doc_tokens": doc_tokens,
                        "group_id": group_id,
                        "rubric_id": rubric_id,
                        "rubric_idx": r_idx,
                        "burst_idx": burst_idx,
                        "pass_idx": pass_idx,
                        "sibling_idx": sibling_idx,
                        "group_size": burst_size,
                        "num_rubrics": num_rubrics,
                        "schedule": schedule,
                        "is_first_rubric_seen": is_first,
                        "rubric_prefix_chars": len(rubric_prefix),
                    },
                )
            )
    return bundles


def generate_multi_rubric_soak_bundles(
    num_rubrics: int = W7_DEFAULT_NUM_RUBRICS,
    num_bursts: int = 48,
    burst_size: int = W7_DEFAULT_BURST_SIZE,
    schedule: Literal["round_robin", "zipf"] = "round_robin",
    zipf_alpha: float = 0.8,
    start_burst: int = 0,
    rubric_tokens: int = 6912,
    doc_tokens: int = 384,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
) -> list[DecisionBundle]:
    """W7: High-throughput multi-tenant soak rotating across a fixed pool of distinct rubrics.

    Revisits a fixed pool of `num_rubrics` distinct `rubric_tokens` policy rubrics across
    `num_bursts` bursts of `burst_size` unique documents (`doc_tokens` each).
    """
    return _generate_multi_rubric_soak_bundles(
        num_rubrics=num_rubrics,
        num_bursts=num_bursts,
        burst_size=burst_size,
        schedule=schedule,
        zipf_alpha=zipf_alpha,
        start_burst=start_burst,
        rubric_tokens=rubric_tokens,
        doc_tokens=doc_tokens,
        seed=seed,
        corpus=corpus,
    )


def generate_workload_bundles(
    workload: str | WorkloadDefinition,
    num_requests: int,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
) -> list[DecisionBundle]:
    if num_requests <= 0:
        return []
    defn = resolve_workload(workload) if isinstance(workload, str) else workload
    provider = corpus or PublicCorpusProvider()
    if defn.workload_id == "W4-shared-rubric-burst":
        num_groups = max(1, (num_requests + 7) // 8)
        return generate_shared_rubric_burst_bundles(
            num_groups=num_groups, group_size=8, seed=seed, corpus=provider
        )[:num_requests]
    if defn.workload_id == "W5-agent-loop-edits":
        per_traj = 12
        num_traj = max(1, (num_requests + per_traj - 1) // per_traj)
        return generate_agent_loop_bundles(
            num_trajectories=num_traj, steps=8, seed=seed, corpus=provider
        )[:num_requests]
    if defn.workload_id == "W6-multimodal-gui-agent":
        per_group = 8
        num_groups = max(1, (num_requests + per_group - 1) // per_group)
        return generate_multimodal_gui_bundles(
            num_groups=num_groups, seed=seed, corpus=provider
        )[:num_requests]
    if defn.workload_id == "W7-multi-rubric-soak":
        burst_size = W7_DEFAULT_BURST_SIZE
        num_bursts = max(1, (num_requests + burst_size - 1) // burst_size)
        return generate_multi_rubric_soak_bundles(
            num_rubrics=W7_DEFAULT_NUM_RUBRICS,
            num_bursts=num_bursts,
            burst_size=burst_size,
            seed=seed,
            corpus=provider,
        )[:num_requests]

    questions = build_questions(defn)
    bundles: list[DecisionBundle] = []
    for idx in range(num_requests):
        ctx = provider.build_context(defn.context_tokens, seed=seed, request_idx=idx)
        bundles.append(
            DecisionBundle(
                bundle_id=f"{defn.short_name.lower()}_{idx:04d}",
                context=ctx,
                questions=questions,
                metadata={"workload_id": defn.workload_id, "context_tokens": defn.context_tokens},
            )
        )
    return bundles


def generate_correlated_key_stress_bundles(num_bundles: int = 4) -> list[DecisionBundle]:
    """Stress bundles with highly repetitive structured telemetry to catch linear-attention/GDN instability."""
    defn = WORKLOADS["W1-inline-triage"]
    questions = build_questions(defn)
    patterns = (
        "EVENT=ALLOW SRC=10.0.0.1 DST=10.0.0.2 PORT=443 STATUS=200 BYTES=512; ",
        "METRIC cpu_util=0.42 mem_util=0.61 io_wait=0.01 queue_depth=0; ",
        "AUDIT ok=true actor=svc-healthcheck resource=read-only action=ping; ",
        "TRACE span=router-check latency_ms=1.2 retry=0 error=none; ",
    )
    bundles: list[DecisionBundle] = []
    for i in range(num_bundles):
        pat = patterns[i % len(patterns)]
        ctx = f"[Stress {i}] " + (pat * 32)
        bundles.append(
            DecisionBundle(
                bundle_id=f"stress_corr_{i:02d}",
                context=ctx.strip(),
                questions=questions,
                metadata={"stress_type": "correlated_repeated_keys"},
            )
        )
    return bundles
