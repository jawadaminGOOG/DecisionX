"""Abstract wire adapter interface for System-One and Decisions API servers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class CanonicalQuestion:
    """Protocol-neutral typed question definition."""

    qid: str
    qtype: Literal["noul", "choice", "score"]
    instructions: str
    # For choice: dict[option_key, description]; for score: list[level_desc]; for noul: optional {"true": ..., "false": ...}
    criteria: dict[str, str] | list[str] | None = None


@dataclass(frozen=True)
class DecisionBundle:
    """One shared context paired with Q isolated typed questions."""

    bundle_id: str
    context: str
    questions: list[CanonicalQuestion]
    metadata: dict[str, Any] = field(default_factory=dict)
    media: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class CanonicalResponse:
    """Normalized probability distributions per question returned by an engine."""

    # Mapping qid -> normalized probability distribution over canonical option labels
    probabilities: dict[str, dict[str, float]]
    input_tokens: int | None = None
    output_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class DecisionAdapter(ABC):
    """Translates canonical DecisionBundle requests to/from a serving engine's HTTP API."""

    name: str
    default_endpoint_path: str

    def resolve_url(self, base_url: str) -> str:
        base = base_url.rstrip("/")
        if base.endswith(self.default_endpoint_path):
            return base
        return f"{base}{self.default_endpoint_path}"

    @abstractmethod
    def build_payload(self, model: str, bundle: DecisionBundle) -> dict[str, Any]:
        """Serialize a canonical DecisionBundle into the server's native JSON payload."""

    @abstractmethod
    def parse_response(self, body: dict[str, Any], bundle: DecisionBundle) -> CanonicalResponse:
        """Parse server JSON response into canonical normalized probability dicts."""
