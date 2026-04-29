from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState
from src.services.onboarding.onboarding import run_onboarding_node as run_onboarding_service


def run_onboarding_node(state: dict[str, Any]) -> AdminOnboardingState:
    return run_onboarding_service(state)
