from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState, append_message, ensure_state, normalize_text, utc_now_iso


FAQ_RESPONSES: list[tuple[str, str]] = [
    (
        "role",
        "Use role templates first (admin, manager, member), then narrow permissions to least privilege per department.",
    ),
    (
        "permission",
        "Permissions should map to business responsibility. Start broad in staging, then lock down before production launch.",
    ),
    (
        "invite",
        "Prepare a CSV with name, email, role, and department, then upload it as the invite list to onboard users in bulk.",
    ),
    (
        "policy",
        "Security policy acceptance should happen before go-live so audit and access decisions are enforceable from day one.",
    ),
    (
        "sso",
        "If SSO is used, validate domain ownership, group sync mapping, and fallback admin login before enabling enforcement.",
    ),
    (
        "audit",
        "Enable audit logs for role changes, invite actions, and policy approvals; this helps both compliance and incident review.",
    ),
    (
        "launch",
        "Before launch, confirm documents, role definitions, invite list upload, and a dry-run with at least one admin and one member.",
    ),
]


def _pick_answer(text: str) -> str:
    normalized = normalize_text(text)
    for keyword, response in FAQ_RESPONSES:
        if keyword in normalized:
            return response
    return (
        "I can help with onboarding policy, roles, invites, audit setup, and launch readiness. "
        "Share the exact part you want to solve and I will give a step-by-step answer."
    )


def run_doubt_solver_node(state: dict[str, Any]) -> AdminOnboardingState:
    next_state = ensure_state(state)
    next_state["current_node"] = "doubt_solver"
    next_state["last_update_iso"] = utc_now_iso()

    question = next_state.get("input_text", "")
    answer = _pick_answer(question)
    append_message(next_state, answer)

    if next_state.get("status") not in {"needs_input", "blocked", "error"}:
        next_state["status"] = "in_progress"
    return next_state
