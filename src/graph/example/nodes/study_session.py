from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState
from src.services.onboarding.study_session import run_study_session_node as run_study_session_service


def run_study_session_node(state: dict[str, Any]) -> AdminOnboardingState:
    return run_study_session_service(state)
