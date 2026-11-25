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


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(..., description="Hugging Face or canonical model ID, e.g., jaredpalmer/kev-27b")
    precision: Literal["bf16", "fp16", "fp8", "fp4", "int8", "int4"] = Field(..., description="Weight precision")
    state_precision: str | None = Field(default=None, description="Optional KV/recurrent state precision")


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


class ExactnessGateResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    num_bundles_checked: int = Field(..., ge=1)
    num_questions_checked: int = Field(..., ge=1)
    max_tvd: float = Field(..., ge=0.0)
    mean_tvd: float = Field(..., ge=0.0)
    max_abs_diff: float = Field(..., ge=0.0)
    top1_moved_count: int = Field(default=0, ge=0)
    correlated_key_nonfinite_count: int = Field(default=0, ge=0)
    tvd_threshold: float = Field(default=0.01, gt=0.0)
    passed: bool


class CalibrationResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    suite: str = Field(..., description="Public labeled evaluation suite, e.g., hotchpotch/S1MB-english-v1 or kev-smoke-v1")
    num_cases: int = Field(..., ge=1)
    accuracy: float = Field(..., ge=0.0, le=1.0)
    brier_score: float = Field(..., ge=0.0)
    ece: float = Field(..., ge=0.0, le=1.0)
    nll: float | None = Field(default=None, ge=0.0)
    accuracy_at_0_9: float | None = Field(default=None, ge=0.0, le=1.0)
    confident_error_rate_at_0_9: float | None = Field(default=None, ge=0.0, le=1.0)


class VerificationGates(BaseModel):
    model_config = ConfigDict(extra="allow")

    reliability_pass: bool
    exactness: ExactnessGateResult | None = None
    calibration: CalibrationResult | None = None

    @property
    def all_hard_gates_pass(self) -> bool:
        if not self.reliability_pass:
            return False
        if self.exactness is not None and not self.exactness.passed:
            return False
        return True


class DecisionXResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default=SCHEMA_VERSION)
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    hardware: HardwareSpec
    engine: EngineSpec
    model: ModelSpec
    parallelism: ParallelismSpec
    workload: WorkloadSpec
    metrics: PerformanceMetrics
    gates: VerificationGates
    metadata: dict[str, Any] = Field(default_factory=dict)
