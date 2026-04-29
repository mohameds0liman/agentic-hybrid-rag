from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState
from src.services.onboarding.exam_prep import run_exam_prep_node as run_exam_prep_service


def run_exam_prep_node(state: dict[str, Any]) -> AdminOnboardingState:
    return run_exam_prep_service(state)
