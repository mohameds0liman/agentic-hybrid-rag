from __future__ import annotations

from typing import Any

from src.graph.example.state import (
    AdminOnboardingState,
    append_message,
    calculate_completion,
    create_action_item,
    ensure_state,
    list_missing_fields,
    utc_now_iso,
)


def _missing_field_to_action(missing_field: str) -> tuple[str, str]:
    map_table = {
        "organization.name": ("Set organization name", "Record the official organization name in onboarding profile."),
        "organization.industry": ("Set organization industry", "Capture the industry/sector used for policy templates."),
        "organization.country": ("Set organization country", "Set the legal operating country for compliance defaults."),
        "organization.size": ("Set team size", "Provide expected user count for role and invite planning."),
        "admin_profile.full_name": ("Capture admin full name", "Set the admin full name for audit records."),
        "admin_profile.email": ("Capture admin email", "Set the admin email for alerts and ownership."),
        "goals": ("Define onboarding goals", "List top goals to prioritize the onboarding sequence."),
        "required_documents.organization_profile": (
            "Complete organization profile document",
            "Mark organization profile as completed and verified.",
        ),
        "required_documents.admin_identity_verified": (
            "Complete admin identity verification",
            "Finish admin identity checks before launch.",
        ),
        "required_documents.security_policy_accepted": (
            "Accept security policy",
            "Confirm policy acceptance by responsible stakeholders.",
        ),
        "required_documents.user_roles_defined": (
            "Define user roles",
            "Finalize role matrix and least-privilege permissions.",
        ),
        "required_documents.invite_list_uploaded": (
            "Upload invite list",
            "Upload or sync initial list of users to onboard.",
        ),
        "required_documents.launch_date_set": (
            "Set launch date",
            "Pick and confirm a go-live date for onboarding completion.",
        ),
    }
    return map_table.get(missing_field, ("Resolve missing onboarding field", f"Provide value for {missing_field}."))


def _default_rollout_plan() -> list[dict[str, Any]]:
    return [
        create_action_item(
            title="Create workspace structure",
            description="Finalize workspace naming, departments, and ownership boundaries.",
            owner="admin",
            priority="high",
            due_in_days=1,
        ),
        create_action_item(
            title="Configure role-based access",
            description="Apply role templates for admins, managers, and standard users.",
            owner="security-admin",
            priority="high",
            due_in_days=2,
        ),
        create_action_item(
            title="Import first user batch",
            description="Upload invite list and trigger welcome emails.",
            owner="operations-admin",
            priority="medium",
            due_in_days=2,
        ),
        create_action_item(
            title="Run onboarding dry-run",
            description="Validate permissions, notifications, and approval flow with test accounts.",
            owner="project-owner",
            priority="medium",
            due_in_days=3,
        ),
    ]


def run_adaptive_planner_node(state: dict[str, Any]) -> AdminOnboardingState:
    next_state = ensure_state(state)
    next_state["current_node"] = "adaptive_planner"
    next_state["last_update_iso"] = utc_now_iso()

    missing_fields = list_missing_fields(next_state)
    next_state["missing_fields"] = missing_fields

    action_items: list[dict[str, Any]] = []
    if missing_fields:
        for missing_field in missing_fields:
            title, description = _missing_field_to_action(missing_field)
            action_items.append(
                create_action_item(
                    title=title,
                    description=description,
                    owner="admin",
                    priority="high",
                    due_in_days=1,
                )
            )
        next_state["status"] = "needs_input"
        append_message(
            next_state,
            "I prepared a focused action list. Complete the highlighted profile and document tasks first, then I can finalize the launch plan.",
        )
    else:
        action_items = _default_rollout_plan()
        completion = calculate_completion(next_state)
        next_state["status"] = "ready_for_launch" if completion >= 0.9 else "in_progress"
        append_message(
            next_state,
            "Adaptive rollout plan is ready: structure workspace, configure roles, import users, and run a dry-run before launch.",
        )

    next_state["action_items"] = action_items
    next_state["completion_score"] = calculate_completion(next_state)
    return next_state
