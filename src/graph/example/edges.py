from __future__ import annotations

from .state import AdminOnboardingState, normalize_text


def _needs_recovery(state: AdminOnboardingState) -> bool:
    return bool(state.get("error")) or state.get("status") in {"error", "blocked"}


def after_router(state: AdminOnboardingState) -> str:
    route = state.get("route_decision")
    if route in {
        "onboarding",
        "adaptive_planner",
        "doubt_solver",
        "study_session",
        "exam_prep",
        "progress_tracker",
        "recovery_mode",
    }:
        return route
    return "onboarding"


def after_onboarding(state: AdminOnboardingState) -> str:
    if _needs_recovery(state):
        return "recovery_mode"
    if state.get("intent") == "ask_question":
        text = normalize_text(state.get("input_text", ""))
        if any(token in text for token in ["how to", "guide", "walkthrough"]):
            return "study_session"
        return "doubt_solver"
    return "adaptive_planner"


def after_adaptive_planner(state: AdminOnboardingState) -> str:
    if _needs_recovery(state):
        return "recovery_mode"
    if state.get("intent") == "launch":
        return "exam_prep"
    return "progress_tracker"


def after_doubt_solver(state: AdminOnboardingState) -> str:
    if _needs_recovery(state):
        return "recovery_mode"
    return "progress_tracker"


def after_study_session(state: AdminOnboardingState) -> str:
    if _needs_recovery(state):
        return "recovery_mode"
    return "progress_tracker"


def after_exam_prep(state: AdminOnboardingState) -> str:
    if state.get("status") == "completed":
        return "__end__"
    if _needs_recovery(state):
        return "recovery_mode"
    return "progress_tracker"


def after_progress_tracker(state: AdminOnboardingState) -> str:
    if state.get("status") == "completed":
        return "__end__"
    if _needs_recovery(state):
        return "recovery_mode"
    if state.get("intent") == "launch" or state.get("status") == "ready_for_launch":
        return "exam_prep"
    if state.get("intent") == "request_plan":
        return "adaptive_planner"
    if state.get("intent") == "ask_question":
        text = normalize_text(state.get("input_text", ""))
        if "how to" in text or "tutorial" in text:
            return "study_session"
        return "doubt_solver"
    return "onboarding"


def after_recovery_mode(state: AdminOnboardingState) -> str:
    if state.get("status") == "completed":
        return "__end__"
    if state.get("recovery_attempts", 0) >= 3 and state.get("status") == "blocked":
        return "__end__"
    return "onboarding"


def should_end(state: AdminOnboardingState) -> bool:
    if state.get("status") == "completed":
        return True
    if state.get("recovery_attempts", 0) >= 3 and state.get("status") == "blocked":
        return True
    return False
