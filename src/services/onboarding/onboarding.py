from __future__ import annotations

import re
from typing import Any

from src.graph.example.state import (
    AdminOnboardingState,
    append_message,
    calculate_completion,
    ensure_state,
    extract_email,
    extract_named_value,
    list_missing_fields,
    set_document_status,
    split_goals,
    upsert_unique,
    utc_now_iso,
)


def _extract_full_name(text: str) -> str | None:
    patterns = [
        r"\bmy name is\s+([A-Za-z][A-Za-z\s'\-]{2,60})",
        r"\bi am\s+([A-Za-z][A-Za-z\s'\-]{2,60})",
        r"\badmin\s*[:=]\s*([A-Za-z][A-Za-z\s'\-]{2,60})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return " ".join(part.capitalize() for part in match.group(1).strip().split())
    return None


def _extract_timezone(text: str) -> str | None:
    direct = extract_named_value(text, ["timezone", "time zone", "tz"])
    if direct:
        return direct

    match = re.search(r"\b(?:UTC|GMT)\s*[+-]\s*\d{1,2}(?::\d{2})?\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(0).replace(" ", "").upper()

    match = re.search(r"\b[A-Za-z]+\/[A-Za-z_]+\b", text)
    if match:
        return match.group(0)
    return None


def _extract_team_size(text: str) -> str | None:
    direct = extract_named_value(text, ["team size", "organization size", "company size", "users"])
    if direct:
        return direct
    match = re.search(r"\b(\d{1,5})\s*(users|employees|members|people)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def _extract_departments(text: str) -> list[str]:
    value = extract_named_value(text, ["departments", "teams"])
    if not value:
        return []
    chunks = re.split(r",|/| and ", value, flags=re.IGNORECASE)
    return [chunk.strip().title() for chunk in chunks if chunk.strip()]


def _extract_profile_payload(text: str) -> dict[str, Any]:
    payload: dict[str, Any] = {}

    org_name = extract_named_value(text, ["organization", "organization name", "company", "company name"])
    if org_name:
        payload["organization.name"] = org_name

    industry = extract_named_value(text, ["industry", "sector", "domain"])
    if industry:
        payload["organization.industry"] = industry

    country = extract_named_value(text, ["country", "region", "location"])
    if country:
        payload["organization.country"] = country

    timezone_value = _extract_timezone(text)
    if timezone_value:
        payload["organization.timezone"] = timezone_value

    size = _extract_team_size(text)
    if size:
        payload["organization.size"] = size

    departments = _extract_departments(text)
    if departments:
        payload["organization.departments"] = departments

    name = _extract_full_name(text)
    if name:
        payload["admin_profile.full_name"] = name

    email = extract_email(text)
    if email:
        payload["admin_profile.email"] = email

    title = extract_named_value(text, ["title", "job title", "role"])
    if title:
        payload["admin_profile.title"] = title

    phone = extract_named_value(text, ["phone", "mobile", "contact number"])
    if phone:
        payload["admin_profile.phone"] = phone

    language = extract_named_value(text, ["language", "preferred language"])
    if language:
        payload["admin_profile.preferred_language"] = language.lower()

    goals = split_goals(text)
    if goals:
        payload["goals"] = goals

    return payload


def _apply_profile_payload(state: AdminOnboardingState, payload: dict[str, Any]) -> None:
    for key, value in payload.items():
        if key.startswith("organization."):
            field = key.split(".", 1)[1]
            if field == "departments":
                state["organization"]["departments"] = upsert_unique(state["organization"]["departments"], value)
            else:
                state["organization"][field] = str(value).strip()
        elif key.startswith("admin_profile."):
            field = key.split(".", 1)[1]
            state["admin_profile"][field] = str(value).strip()
        elif key == "goals":
            state["goals"] = upsert_unique(state["goals"], [str(goal) for goal in value])


def _apply_document_signals(state: AdminOnboardingState, text: str) -> None:
    lowered = text.lower()
    document_signals = {
        "organization_profile": ["organization profile ready", "profile completed", "company profile completed"],
        "admin_identity_verified": ["identity verified", "admin verified", "kyc done"],
        "security_policy_accepted": ["security policy accepted", "accepted policy", "policy approved"],
        "user_roles_defined": ["roles defined", "rbac configured", "permissions configured"],
        "invite_list_uploaded": ["invite list uploaded", "users imported", "bulk invite uploaded"],
        "launch_date_set": ["launch date set", "go live date", "launch scheduled"],
    }
    for key, patterns in document_signals.items():
        if any(pattern in lowered for pattern in patterns):
            set_document_status(state, key, True)


def _question_for_field(missing_field: str) -> str:
    prompts = {
        "organization.name": "please share the organization name.",
        "organization.industry": "what is the organization industry?",
        "organization.country": "which country is the organization based in?",
        "organization.size": "what is the team size or expected number of users?",
        "admin_profile.full_name": "what is the full name of the onboarding admin?",
        "admin_profile.email": "what is the admin email?",
        "goals": "what are your top onboarding goals (for example: role setup, invite users, security baseline)?",
        "required_documents.organization_profile": "confirm when the organization profile document is completed.",
        "required_documents.admin_identity_verified": "confirm when admin identity verification is done.",
        "required_documents.security_policy_accepted": "confirm when security policy acceptance is completed.",
        "required_documents.user_roles_defined": "confirm when user roles and permissions are defined.",
        "required_documents.invite_list_uploaded": "confirm when the invite list is uploaded.",
        "required_documents.launch_date_set": "share or confirm the launch date.",
    }
    return prompts.get(missing_field, f"please provide: {missing_field}.")


def run_onboarding_node(state: dict[str, Any]) -> AdminOnboardingState:
    next_state = ensure_state(state)
    next_state["current_node"] = "onboarding"
    next_state["last_update_iso"] = utc_now_iso()

    text = (next_state.get("input_text") or "").strip()
    if text:
        profile_payload = _extract_profile_payload(text)
        _apply_profile_payload(next_state, profile_payload)
        _apply_document_signals(next_state, text)

    next_state["missing_fields"] = list_missing_fields(next_state)
    next_state["completion_score"] = calculate_completion(next_state)

    if not text and not next_state["conversation"]:
        append_message(
            next_state,
            "Welcome. Share your organization name, industry, country, team size, admin name, and admin email to start onboarding.",
        )
        next_state["status"] = "needs_input"
        return next_state

    if next_state["missing_fields"]:
        prompt = _question_for_field(next_state["missing_fields"][0])
        append_message(next_state, f"I captured your update. Next step: {prompt}")
        next_state["status"] = "needs_input"
    else:
        append_message(
            next_state,
            "Core onboarding profile is complete. I will now create your rollout plan.",
        )
        next_state["status"] = "in_progress"

    return next_state
