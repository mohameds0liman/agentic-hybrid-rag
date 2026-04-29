from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState
from src.services.onboarding.progress_tracker import run_progress_tracker_node as run_progress_tracker_service


def run_progress_tracker_node(state: dict[str, Any]) -> AdminOnboardingState:
    return run_progress_tracker_service(state)
