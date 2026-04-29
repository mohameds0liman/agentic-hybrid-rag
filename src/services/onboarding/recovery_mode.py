from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState, append_message, ensure_state, utc_now_iso


def run_recovery_mode_node(state: dict[str, Any]) -> AdminOnboardingState:
    next_state = ensure_state(state)
    next_state["current_node"] = "recovery_mode"
    next_state["last_update_iso"] = utc_now_iso()
    next_state["recovery_attempts"] += 1

    error = next_state.get("error")
    blockers = next_state.get("blocked_reasons", [])

    recovery_actions: list[str] = []
    if error:
        recovery_actions.append(f"Resolve runtime issue: {error}")
        if "runtime_error" not in next_state["risk_flags"]:
            next_state["risk_flags"].append("runtime_error")
        next_state["error"] = None

    if blockers:
        recovery_actions.extend(blockers[:5])

    if not recovery_actions:
        recovery_actions.append("No active blocker found. Re-run onboarding with the missing admin/org details.")

    if next_state["recovery_attempts"] >= 3 and blockers:
        next_state["status"] = "blocked"
        append_message(
            next_state,
            "Recovery retried multiple times and onboarding is still blocked. Escalate to an organization owner for manual resolution.",
        )
    else:
        next_state["status"] = "needs_input"
        append_message(
            next_state,
            "Recovery mode activated. Please resolve the following items:\n" + "\n".join(f"- {item}" for item in recovery_actions),
        )

    return next_state
