"""Canonical Pydantic v2 schema for DecisionX v0.2 submission artifacts (backward-compatible with v0.1)."""
from __future__ import annotations

import warnings
from datetime import datetime, timezone
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator


SCHEMA_VERSION = "decisionx/v0.2"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"decisionx/v0.1", "decisionx/v0.2"})


class AccelInfo(NamedTuple):
    short_name: str
    color: str
    cores_per_chip: int


# Unified canonical accelerator registry: accelerator_id -> (short_name, colorblind_safe_hex, cores_per_chip).
# Colors are fixed per accelerator (>= 10 distinct colors) so colors never wrap or shuffle alphabetically per chart.
ACCEL_REGISTRY: dict[str, AccelInfo] = {
    "tpu-v7x": AccelInfo("TPU v7x", "#059669", 2),
    "tpu-v6e": AccelInfo("TPU v6e", "#0891b2", 1),
    "tpu-v5e": AccelInfo("TPU v5e", "#65a30d", 1),
    "nvidia-b200": AccelInfo("B200", "#2563eb", 1),
    "nvidia-h100": AccelInfo("H100", "#ea580c", 1),
    "nvidia-h200": AccelInfo("H200", "#d97706", 1),
    "nvidia-rtx-pro-6000": AccelInfo("RTX PRO 6000", "#7c3aed", 1),
    "nvidia-l40s": AccelInfo("L40S", "#db2777", 1),
    "nvidia-l4": AccelInfo("L4", "#dc2626", 1),
    "nvidia-a100-40gb": AccelInfo("A100 40GB", "#b45309", 1),
    "nvidia-a100-80gb": AccelInfo("A100 80GB", "#64748b", 1),
}


def is_full_s1mb_suite(suite: str) -> bool:
    """Return True only for the full S1MB suite (rejecting single-split `:subset` filters)."""
    base = suite.strip().split("@", 1)[0].lower()
    if ":" in base:
        return False
    return base in ("s1mb", "hotchpotch/s1mb-english-v1")


def validate_physical_chips(
    accelerator: str,
    physical_chips: float,
    tp: int,
    dp: int,
    ep: int = 1,
) -> None:
    """Validate physical_chips against known accelerator cores_per_chip and (tp, dp, ep).

    - Single-core accelerators (cores_per_chip == 1: tpu-v6e, tpu-v5e, all NVIDIA GPUs):
      physical_chips MUST equal max(tp * dp, ep) (raises ValueError on mismatch).
    - Dual-core accelerators (cores_per_chip == 2: tpu-v7x):
      physical_chips MUST be >= max(tp * dp, ep) / 2.0 (raises ValueError on oversubscription;
      warns if physical_chips > max(tp * dp, ep) / 2.0 indicating idle cores).
    """
    info = ACCEL_REGISTRY.get(accelerator)
    if info is None:
        return
    total_ranks = max(tp * dp, ep)
    min_chips = total_ranks / float(info.cores_per_chip)
    ep_note = f", EP={ep}" if ep > 1 else ""
    if info.cores_per_chip == 1:
        if abs(physical_chips - min_chips) > 1e-6:
            raise ValueError(
                f"Invalid physical_chips={physical_chips} for single-core accelerator '{accelerator}' "
                f"with TP={tp}, DP={dp}{ep_note}: expected physical_chips == max(tp * dp, ep) == {min_chips:g}"
            )
    else:
        if physical_chips < min_chips - 1e-6:
            raise ValueError(
                f"Physically impossible oversubscription for '{accelerator}' "
                f"({info.cores_per_chip} cores/chip): TP={tp}, DP={dp}{ep_note} requires at least "
                f"{min_chips:g} physical chips, got {physical_chips:g}"
            )
        if physical_chips > min_chips + 1e-6:
            warnings.warn(
                f"Idle accelerator cores detected for '{accelerator}': TP={tp}, DP={dp}{ep_note} uses "
                f"{min_chips:g} chip(s) of {physical_chips:g} physical_chips reported.",
                UserWarning,
                stacklevel=3,
            )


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
    embedded_engine_version: str | None = Field(
        default=None,
        description="Optional embedded core runtime version (e.g., flide version inside flide-torchtpu)",
    )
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

    id: Literal[
        "W1-inline-triage",
        "W2-policy-audit",
        "W3-long-doc-eval",
        "W4-shared-rubric-burst",
        "W5-agent-loop-edits",
        "W6-multimodal-gui-agent",
        "W7-multi-rubric-soak",
    ] = Field(...)
    context_tokens: int = Field(..., gt=0)
    questions_per_bundle: int = Field(..., gt=0)
    concurrency: int = Field(..., ge=1)
    corpus_source: str = Field(default="builtin-public-prose", description="Public corpus identifier & revision")
    corpus_revision: str | None = Field(
        default=None,
        description="Pinned Hugging Face dataset revision / commit SHA for corpus reproducibility",
    )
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
    cold_isolated_sum_ms: float | None = Field(
        default=None,
        gt=0,
        description="APC-busted cold isolated Q=1 latency sum (ms) measured in a separate salted timing-only pass",
    )
    cold_state_forking_speedup: float | None = Field(
        default=None,
        gt=0,
        description="APC-busted state-forking speedup = cold_isolated_sum_ms / bundled_mean_ms",
    )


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
    suite_revision: str | None = Field(default=None, description="Pinned calibration dataset revision / commit SHA")
    num_cases: int = Field(..., ge=1)
    accuracy: float = Field(..., ge=0.0, le=1.0)
    brier_score: float = Field(..., ge=0.0)
    brier_formula: str | None = Field(
        default=None,
        description="Brier score formula identifier: symmetric_0_1 = 0.5 * sum_k (p_k - y_k)^2",
    )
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


class CrossEndpointParityResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    reference_url: str = Field(..., description="Reference server URL compared against candidate --base-url")
    num_bundles_checked: int = Field(..., ge=1)
    num_questions_checked: int = Field(..., ge=0)
    max_tvd: float = Field(..., ge=0.0)
    mean_tvd: float = Field(..., ge=0.0)
    max_abs_diff: float = Field(..., ge=0.0)
    top1_moved: int = Field(default=0, ge=0)
    nonfinite: int = Field(default=0, ge=0)
    tvd_threshold: float = Field(default=0.02, gt=0.0)
    mean_tvd_threshold: float = Field(default=0.005, gt=0.0)
    passed: bool


class PairedABVerifyResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    mode: Literal["fp32_exact", "bf16_opt_in", "default_parity"] = Field(
        ...,
        description="Paired A/B verification mode: fp32_exact, bf16_opt_in, or default_parity",
    )
    workloads: list[str] = Field(..., min_length=1)
    num_bundles_checked: int = Field(..., ge=1)
    num_questions_checked: int = Field(..., ge=0)
    max_tvd: float = Field(..., ge=0.0)
    mean_tvd: float = Field(..., ge=0.0)
    top1_moved_count: int = Field(default=0, ge=0)
    baseline_mean_ms: float = Field(..., ge=0.0)
    candidate_mean_ms: float = Field(..., ge=0.0)
    speedup: float = Field(..., ge=0.0)
    latency_regression_pct: float = Field(
        ...,
        description="Percentage latency regression: ((candidate_mean_ms - baseline_mean_ms) / baseline_mean_ms) * 100",
    )
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)


class VerificationGates(BaseModel):
    model_config = ConfigDict(extra="allow")

    reliability_pass: bool
    exactness: ExactnessGateResult | None = None
    calibration: CalibrationResult | None = None
    reference_quality: ReferenceQualityResult | None = None
    reference_parity: CrossEndpointParityResult | None = None
    paired_ab: PairedABVerifyResult | None = None

    @property
    def all_hard_gates_pass(self) -> bool:
        """Hard gates MUST include verified exactness (missing exactness cannot bypass certification)."""
        if not self.reliability_pass:
            return False
        if self.exactness is None or not self.exactness.passed:
            return False
        if self.reference_quality is not None and not self.reference_quality.passed:
            return False
        if self.reference_parity is not None and not self.reference_parity.passed:
            return False
        if self.paired_ab is not None and not self.paired_ab.passed:
            return False
        return True

    def check_certified(self, require_public_calibration: bool = True) -> bool:
        if not self.all_hard_gates_pass or self.calibration is None:
            return False
        if require_public_calibration:
            if not is_full_s1mb_suite(self.calibration.suite) or self.calibration.num_cases < 100:
                return False
        return True

    @property
    def is_certified(self) -> bool:
        return self.check_certified(require_public_calibration=True)


class DecisionXResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default=SCHEMA_VERSION)
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    certification_tier: Literal["certified", "experimental"] = Field(
        default="experimental",
        description="'certified' requires passing all hard gates + public calibration (n>=100 in v0.2) + exact tokenization",
    )
    hardware: HardwareSpec
    engine: EngineSpec
    model: ModelSpec
    parallelism: ParallelismSpec
    workload: WorkloadSpec
    metrics: PerformanceMetrics
    gates: VerificationGates
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_certified(self) -> bool:
        return self.gates.check_certified(require_public_calibration=(self.schema_version != "decisionx/v0.1"))

    @model_validator(mode="after")
    def _validate_hardware_parallelism(self) -> DecisionXResult:
        validate_physical_chips(
            accelerator=self.hardware.accelerator,
            physical_chips=self.hardware.physical_chips,
            tp=self.parallelism.tp,
            dp=self.parallelism.dp,
            ep=self.parallelism.ep,
        )
        if self.schema_version == "decisionx/v0.2" and self.certification_tier == "certified":
            if not self.is_certified or not self.workload.exact_tokenization:
                raise ValueError(
                    "decisionx/v0.2 'certified' tier requires all hard gates passing, "
                    "exact tokenization, and S1MB calibration with num_cases >= 100"
                )
        return self
