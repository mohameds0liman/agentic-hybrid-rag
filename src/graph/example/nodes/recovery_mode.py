from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState
from src.services.onboarding.recovery_mode import run_recovery_mode_node as run_recovery_mode_service


def run_recovery_mode_node(state: dict[str, Any]) -> AdminOnboardingState:
    return run_recovery_mode_service(state)
