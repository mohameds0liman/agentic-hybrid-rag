from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState
from src.services.onboarding.doubt_solver import run_doubt_solver_node as run_doubt_solver_service


def run_doubt_solver_node(state: dict[str, Any]) -> AdminOnboardingState:
    return run_doubt_solver_service(state)
