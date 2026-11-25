"""Protocol-neutral decision-model wire adapters."""
from __future__ import annotations

from .base import CanonicalQuestion, CanonicalResponse, DecisionAdapter, DecisionBundle
from .sglang_decisions import SGLangDecisionsAdapter
from .systemone import SystemOneAdapter

ADAPTERS: dict[str, type[DecisionAdapter]] = {
    "systemone": SystemOneAdapter,
    "sglang-decisions": SGLangDecisionsAdapter,
}


def get_adapter(name: str) -> DecisionAdapter:
    if name not in ADAPTERS:
        raise ValueError(f"Unknown adapter '{name}'. Supported: {sorted(ADAPTERS)}")
    return ADAPTERS[name]()


__all__ = [
    "ADAPTERS",
    "CanonicalQuestion",
    "CanonicalResponse",
    "DecisionAdapter",
    "DecisionBundle",
    "SGLangDecisionsAdapter",
    "SystemOneAdapter",
    "get_adapter",
]
