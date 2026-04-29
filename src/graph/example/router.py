from __future__ import annotations

from typing import Any

from .state import AdminOnboardingState, append_user_message, ensure_state, normalize_text, utc_now_iso


def classify_intent(input_text: str) -> str:
    text = normalize_text(input_text)
    if not text:
        return "status_check"

    greetings = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
    if text in greetings:
        return "smalltalk"

    if any(word in text for word in ["error", "failed", "block", "blocked", "issue", "problem", "recover"]):
        return "recover"
    launch_phrases = [
        "launch now",
        "go live now",
        "finalize onboarding",
        "complete onboarding now",
        "finish onboarding now",
    ]
    if any(phrase in text for phrase in launch_phrases):
        return "launch"
    if any(word in text for word in ["status", "progress", "where are we", "percent", "completion"]):
        return "status_check"
    if any(word in text for word in ["plan", "roadmap", "next step", "milestone"]):
        return "request_plan"
    if any(word in text for word in ["yes", "confirm", "approved", "done", "okay"]):
        return "confirm"
    if "?" in text or any(word in text for word in ["how", "what", "why", "when", "can i", "should i"]):
        return "ask_question"
    return "provide_info"


def decide_route(state: AdminOnboardingState) -> str:
    if state.get("error") or state.get("status") in {"error", "blocked"}:
        return "recovery_mode"

    intent = state.get("intent", "provide_info")
    text = normalize_text(state.get("input_text", ""))

    if intent == "launch":
        return "exam_prep"
    if intent == "request_plan":
        return "adaptive_planner"
    if intent == "status_check":
        return "progress_tracker"
    if intent == "ask_question":
        if any(token in text for token in ["how to", "guide", "tutorial", "walkthrough"]):
            return "study_session"
        return "doubt_solver"
    if intent == "recover":
        return "recovery_mode"
    return "onboarding"


def _should_record_user_message(state: AdminOnboardingState, text: str) -> bool:
    if not text:
        return False
    if not state["conversation"]:
        return True
    last = state["conversation"][-1]
    if last["role"] != "user":
        return True
    return normalize_text(last["content"]) != normalize_text(text)


def route_request_node(state: dict[str, Any]) -> AdminOnboardingState:
    next_state = ensure_state(state)
    user_input = (next_state.get("input_text") or "").strip()

    if _should_record_user_message(next_state, user_input):
        append_user_message(next_state, user_input)

    next_state["turn_count"] += 1
    next_state["intent"] = classify_intent(user_input)
    next_state["route_decision"] = decide_route(next_state)
    next_state["current_node"] = "router"
    next_state["next_node"] = next_state["route_decision"]
    next_state["last_update_iso"] = utc_now_iso()
    return next_state
