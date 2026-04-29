from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState, append_message, calculate_completion, ensure_state, list_missing_fields, utc_now_iso


def _collect_blockers(state: AdminOnboardingState) -> list[str]:
    blockers: list[str] = []
    missing_fields = list_missing_fields(state)

    for item in missing_fields:
        if item.startswith("required_documents."):
            blockers.append(f"Missing required document confirmation: {item.split('.', 1)[1]}")
        else:
            blockers.append(f"Missing required profile field: {item}")

    pending_actions = [item for item in state.get("action_items", []) if item.get("status") not in {"done", "completed"}]
    if pending_actions:
        blockers.append(f"{len(pending_actions)} action item(s) are still pending.")

    return blockers


def run_exam_prep_node(state: dict[str, Any]) -> AdminOnboardingState:
    next_state = ensure_state(state)
    next_state["current_node"] = "exam_prep"
    next_state["last_update_iso"] = utc_now_iso()
    next_state["completion_score"] = calculate_completion(next_state)

    blockers = _collect_blockers(next_state)
    if blockers:
        next_state["blocked_reasons"] = blockers
        next_state["status"] = "needs_input"
        append_message(
            next_state,
            "Launch readiness is not complete yet. Resolve the blockers, then run launch check again:\n"
            + "\n".join(f"- {reason}" for reason in blockers[:6]),
        )
        return next_state

    next_state["blocked_reasons"] = []
    if next_state.get("intent") in {"launch", "confirm"} or next_state.get("launch_approved"):
        next_state["launch_approved"] = True
        next_state["status"] = "completed"
        append_message(next_state, "Launch approved. Admin organization onboarding is now completed.")
    else:
        next_state["status"] = "ready_for_launch"
        append_message(next_state, "All readiness checks passed. Say `launch` to finalize onboarding.")
    return next_state
