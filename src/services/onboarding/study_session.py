from __future__ import annotations

from typing import Any

from src.graph.example.state import AdminOnboardingState, append_message, ensure_state, normalize_text, utc_now_iso


def _detect_topic(text: str) -> str:
    lowered = normalize_text(text)
    if any(token in lowered for token in ["role", "permission", "rbac"]):
        return "roles_and_permissions"
    if any(token in lowered for token in ["invite", "import users", "csv"]):
        return "user_invites"
    if any(token in lowered for token in ["policy", "security", "compliance"]):
        return "security_policy"
    if any(token in lowered for token in ["launch", "go live"]):
        return "launch_readiness"
    return "onboarding_basics"


def _topic_guide(topic: str) -> str:
    guides = {
        "roles_and_permissions": (
            "Role setup playbook:\n"
            "1. List each department and the decisions they own.\n"
            "2. Map each decision to a minimum required permission.\n"
            "3. Create role templates and test with one account per role.\n"
            "4. Freeze changes 24h before launch."
        ),
        "user_invites": (
            "User invite playbook:\n"
            "1. Prepare a clean CSV: name, email, role, department.\n"
            "2. Validate duplicate emails before upload.\n"
            "3. Send invites in waves and monitor delivery failures.\n"
            "4. Reconcile accepted invites with expected headcount."
        ),
        "security_policy": (
            "Security policy playbook:\n"
            "1. Confirm password and MFA requirements.\n"
            "2. Confirm session timeout and device policy.\n"
            "3. Get explicit policy acceptance from stakeholders.\n"
            "4. Archive policy version and acceptance date."
        ),
        "launch_readiness": (
            "Launch readiness checklist:\n"
            "1. Organization profile complete.\n"
            "2. Admin identity verified.\n"
            "3. Roles and invite list finalized.\n"
            "4. Dry-run passed with no critical issues."
        ),
        "onboarding_basics": (
            "Onboarding basics:\n"
            "1. Complete org and admin profile.\n"
            "2. Define goals and roles.\n"
            "3. Upload invites and confirm policies.\n"
            "4. Run readiness review before launch."
        ),
    }
    return guides[topic]


def run_study_session_node(state: dict[str, Any]) -> AdminOnboardingState:
    next_state = ensure_state(state)
    next_state["current_node"] = "study_session"
    next_state["last_update_iso"] = utc_now_iso()

    topic = _detect_topic(next_state.get("input_text", ""))
    append_message(next_state, _topic_guide(topic))

    if next_state.get("status") not in {"needs_input", "blocked", "error"}:
        next_state["status"] = "in_progress"
    return next_state
