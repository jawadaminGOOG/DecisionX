"""Canonical Pydantic v2 schema for DecisionX v0.1 submission artifacts."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


SCHEMA_VERSION = "decisionx/v0.1"


class HardwareSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    accelerator: str = Field(..., description="Physical accelerator identifier, e.g., tpu-v7x, nvidia-b200, nvidia-h100")
    physical_chips: float = Field(..., gt=0, description="Number of physical accelerator chips used for this point")
    topology: str | None = Field(default=None, description="Optional hardware topology, e.g., 2x2x1 or 1x8-nvlink")


class EngineSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = Field(..., description="Serving engine name, e.g., flide, sglang, torchtpu-systemone")
    version: str = Field(default="unknown", description="Engine version or commit SHA")
    adapter: Literal["systemone", "sglang-decisions"] = Field(..., description="Wire protocol adapter used")
    commit_sha: str | None = Field(default=None, description="Optional git commit SHA for engine reproducibility")
    container_digest: str | None = Field(default=None, description="Optional OCI image digest")
    serving_flags: list[str] = Field(default_factory=list, description="Key serving engine flags")


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(..., description="Hugging Face or canonical model ID, e.g., jaredpalmer/kev-27b")
    precision: Literal["bf16", "fp16", "fp8", "fp4", "int8", "int4"] = Field(..., description="Weight precision")
    state_precision: str | None = Field(default=None, description="Optional KV/recurrent state precision")
    checkpoint_sha: str | None = Field(default=None, description="Pinned model checkpoint revision / commit SHA")
    tokenizer_sha: str | None = Field(default=None, description="Pinned tokenizer revision / hash")


class ParallelismSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    tp: int = Field(default=1, ge=1, description="Tensor parallelism degree per replica")
    dp: int = Field(default=1, ge=1, description="Data parallelism (independent replica count)")
    ep: int = Field(default=1, ge=1, description="Expert parallelism degree (MoE models)")


class WorkloadSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: Literal["W1-inline-triage", "W2-policy-audit", "W3-long-doc-eval"] = Field(...)
    context_tokens: int = Field(..., gt=0)
    questions_per_bundle: int = Field(..., gt=0)
    concurrency: int = Field(..., ge=1)
    corpus_source: str = Field(default="builtin-public-prose", description="Public corpus identifier & revision")
    seed: int = Field(default=42)
    exact_tokenization: bool = Field(
        default=False,
        description="True when contexts were sliced using the model's exact tokenizer; required for certified submissions",
    )
    mode: Literal["closed_loop", "open_loop"] = Field(
        default="closed_loop",
        description="Load generation mode: closed_loop (fixed concurrency) or open_loop (Poisson arrivals)",
    )
    arrival_rate_rps: float | None = Field(
        default=None,
        gt=0,
        description="Target Poisson arrival rate in requests/sec when mode == 'open_loop'",
    )
    trial_id: int = Field(default=1, ge=1, description="Repeated trial index (1-based)")
    min_duration_sec: float | None = Field(
        default=None,
        ge=0,
        description="Minimum steady-state measurement window in seconds, if duration-gated",
    )


class PerformanceMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    completed_requests: int = Field(..., ge=0)
    failed_requests: int = Field(..., ge=0)
    wall_time_sec: float = Field(..., gt=0)
    decisions_per_sec_total: float = Field(..., ge=0)
    decisions_per_sec_per_chip: float = Field(..., ge=0)
    records_per_sec_per_chip: float = Field(..., ge=0)
    latency_p50_ms: float = Field(..., ge=0)
    latency_p95_ms: float = Field(..., ge=0)
    latency_p99_ms: float = Field(..., ge=0)
    latency_mean_ms: float = Field(..., ge=0)
    raw_latencies_ms: list[float] | None = Field(
        default=None,
        description="Optional per-request end-to-end latencies (ms) for external tail/CI analysis",
    )


class StateForkingEfficiency(BaseModel):
    model_config = ConfigDict(extra="allow")

    workload_id: str
    questions_per_bundle: int = Field(..., ge=1)
    bundled_mean_ms: float = Field(..., gt=0)
    isolated_sum_mean_ms: float = Field(..., gt=0)
    measured_speedup: float = Field(..., gt=0)
    theoretical_token_reduction: float = Field(..., gt=0)
    efficiency_ratio: float = Field(..., gt=0)


class ExactnessGateResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    num_bundles_checked: int = Field(..., ge=1)
    num_questions_checked: int = Field(..., ge=1)
    max_tvd: float = Field(..., ge=0.0)
    mean_tvd: float = Field(..., ge=0.0)
    max_abs_diff: float = Field(..., ge=0.0)
    top1_moved_count: int = Field(default=0, ge=0)
    correlated_key_nonfinite_count: int = Field(default=0, ge=0)
    tvd_threshold: float = Field(default=0.02, gt=0.0)
    mean_tvd_threshold: float = Field(default=0.005, gt=0.0)
    replicas_checked: int = Field(default=1, ge=1)
    state_forking: list[StateForkingEfficiency] = Field(default_factory=list)
    passed: bool


class CalibrationResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    suite: str = Field(..., description="Public labeled evaluation suite, e.g., hotchpotch/S1MB-english-v1")
    num_cases: int = Field(..., ge=1)
    accuracy: float = Field(..., ge=0.0, le=1.0)
    brier_score: float = Field(..., ge=0.0)
    ece: float = Field(..., ge=0.0, le=1.0)
    nll: float | None = Field(default=None, ge=0.0)
    accuracy_at_0_9: float | None = Field(default=None, ge=0.0, le=1.0)
    confident_error_rate_at_0_9: float | None = Field(default=None, ge=0.0, le=1.0)


class ReferenceQualityResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    reference_label: str = Field(..., description="Trusted BF16 reference identifier, e.g., bf16-flide-b200")
    suite: str
    accuracy_delta: float = Field(..., description="candidate.accuracy - reference.accuracy (negative = drop)")
    brier_delta: float = Field(..., description="candidate.brier_score - reference.brier_score (positive = worse)")
    max_accuracy_drop: float = Field(default=0.02, ge=0.0)
    max_brier_increase: float = Field(default=0.02, ge=0.0)
    passed: bool


class VerificationGates(BaseModel):
    model_config = ConfigDict(extra="allow")

    reliability_pass: bool
    exactness: ExactnessGateResult | None = None
    calibration: CalibrationResult | None = None
    reference_quality: ReferenceQualityResult | None = None

    @property
    def all_hard_gates_pass(self) -> bool:
        """Hard gates MUST include verified exactness (missing exactness cannot bypass certification)."""
        if not self.reliability_pass:
            return False
        if self.exactness is None or not self.exactness.passed:
            return False
        if self.reference_quality is not None and not self.reference_quality.passed:
            return False
        return True

    @property
    def is_certified(self) -> bool:
        return self.all_hard_gates_pass and self.calibration is not None


class DecisionXResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default=SCHEMA_VERSION)
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    certification_tier: Literal["certified", "experimental"] = Field(
        default="experimental",
        description="'certified' requires passing all hard gates + calibration + exact tokenization",
    )
    hardware: HardwareSpec
    engine: EngineSpec
    model: ModelSpec
    parallelism: ParallelismSpec
    workload: WorkloadSpec
    metrics: PerformanceMetrics
    gates: VerificationGates
    metadata: dict[str, Any] = Field(default_factory=dict)
