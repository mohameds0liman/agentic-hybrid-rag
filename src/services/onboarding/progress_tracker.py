from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState, append_message, calculate_completion, ensure_state, list_missing_fields, utc_now_iso


def _docs_progress(required_documents: dict[str, bool]) -> tuple[int, int]:
    total = len(required_documents)
    done = sum(1 for _, value in required_documents.items() if value)
    return done, total


def run_progress_tracker_node(state: dict[str, Any]) -> AdminOnboardingState:
    next_state = ensure_state(state)
    next_state["current_node"] = "progress_tracker"
    next_state["last_update_iso"] = utc_now_iso()

    missing = list_missing_fields(next_state)
    completion = calculate_completion(next_state)
    docs_done, docs_total = _docs_progress(next_state["required_documents"])

    next_state["missing_fields"] = missing
    next_state["completion_score"] = completion

    if next_state.get("status") == "completed":
        append_message(next_state, f"Onboarding complete. Final score: {int(completion * 100)}%.")
        return next_state

    if next_state.get("blocked_reasons"):
        next_state["status"] = "blocked"
    elif not missing:
        next_state["status"] = "ready_for_launch"
    elif completion < 0.5:
        next_state["status"] = "needs_input"
    else:
        next_state["status"] = "in_progress"

    if missing:
        preview = ", ".join(missing[:3])
        suffix = "..." if len(missing) > 3 else ""
        append_message(
            next_state,
            f"Progress: {int(completion * 100)}%. Documents: {docs_done}/{docs_total}. Remaining: {preview}{suffix}",
        )
    else:
        append_message(
            next_state,
            f"Progress: {int(completion * 100)}%. All required fields and documents are complete.",
        )
    return next_state
