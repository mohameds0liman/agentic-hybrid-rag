from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState
from src.services.onboarding.adaptive_planner import run_adaptive_planner_node as run_adaptive_planner_service


def run_adaptive_planner_node(state: dict[str, Any]) -> AdminOnboardingState:
    return run_adaptive_planner_service(state)
