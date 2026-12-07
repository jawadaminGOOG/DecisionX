"""Canonical DecisionX v1 stateless workload shapes and deterministic public-corpus payload builders."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Callable, Literal

from .adapters.base import CanonicalQuestion, DecisionBundle


@dataclass(frozen=True)
class WorkloadDefinition:
    workload_id: Literal["W1-inline-triage", "W2-policy-audit", "W3-long-doc-eval"]
    short_name: str
    display_name: str
    context_tokens: int
    num_questions: int
    noul_count: int
    choice_count: int
    score_count: int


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
}


def resolve_workload(name: str) -> WorkloadDefinition:
    key = WORKLOAD_ALIASES.get(name, name)
    if key not in WORKLOADS:
        raise ValueError(f"Unknown workload '{name}'. Supported: {list(WORKLOADS)} (or W1, W2, W3)")
    return WORKLOADS[key]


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


def generate_workload_bundles(
    workload: str | WorkloadDefinition,
    num_requests: int,
    seed: int = 42,
    corpus: PublicCorpusProvider | None = None,
) -> list[DecisionBundle]:
    defn = resolve_workload(workload) if isinstance(workload, str) else workload
    provider = corpus or PublicCorpusProvider()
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
