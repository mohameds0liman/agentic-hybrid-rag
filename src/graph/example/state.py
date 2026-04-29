from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import re
import uuid
from typing import Any, Literal, TypedDict


IntentType = Literal[
    "provide_info",
    "ask_question",
    "request_plan",
    "status_check",
    "confirm",
    "launch",
    "recover",
    "smalltalk",
]

RouteName = Literal[
    "onboarding",
    "adaptive_planner",
    "doubt_solver",
    "study_session",
    "exam_prep",
    "progress_tracker",
    "recovery_mode",
]

WorkflowStatus = Literal[
    "in_progress",
    "needs_input",
    "ready_for_launch",
    "blocked",
    "completed",
    "error",
]


class MessageItem(TypedDict):
    role: str
    content: str
    at: str


class ActionItem(TypedDict):
    id: str
    title: str
    description: str
    owner: str
    status: str
    priority: str
    due_in_days: int


class OrganizationProfile(TypedDict):
    name: str
    industry: str
    country: str
    timezone: str
    size: str
    departments: list[str]


class AdminProfile(TypedDict):
    full_name: str
    email: str
    title: str
    phone: str
    preferred_language: str


class AdminOnboardingState(TypedDict):
    session_id: str
    input_text: str
    user_role: str
    organization: OrganizationProfile
    admin_profile: AdminProfile
    team_members: list[dict[str, str]]
    goals: list[str]
    required_documents: dict[str, bool]
    policies_confirmed: list[str]
    action_items: list[ActionItem]
    missing_fields: list[str]
    intent: IntentType
    route_decision: RouteName
    current_node: str
    next_node: str
    status: WorkflowStatus
    completion_score: float
    blocked_reasons: list[str]
    risk_flags: list[str]
    conversation: list[MessageItem]
    last_assistant_message: str
    notes: list[str]
    launch_approved: bool
    error: str | None
    recovery_attempts: int
    turn_count: int
    last_update_iso: str


DEFAULT_REQUIRED_DOCUMENTS: dict[str, bool] = {
    "organization_profile": False,
    "admin_identity_verified": False,
    "security_policy_accepted": False,
    "user_roles_defined": False,
    "invite_list_uploaded": False,
    "launch_date_set": False,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().lower()


def _default_state(session_id: str | None = None) -> AdminOnboardingState:
    sid = session_id or f"session-{uuid.uuid4().hex[:10]}"
    return {
        "session_id": sid,
        "input_text": "",
        "user_role": "admin",
        "organization": {
            "name": "",
            "industry": "",
            "country": "",
            "timezone": "",
            "size": "",
            "departments": [],
        },
        "admin_profile": {
            "full_name": "",
            "email": "",
            "title": "",
            "phone": "",
            "preferred_language": "en",
        },
        "team_members": [],
        "goals": [],
        "required_documents": deepcopy(DEFAULT_REQUIRED_DOCUMENTS),
        "policies_confirmed": [],
        "action_items": [],
        "missing_fields": [],
        "intent": "provide_info",
        "route_decision": "onboarding",
        "current_node": "router",
        "next_node": "onboarding",
        "status": "in_progress",
        "completion_score": 0.0,
        "blocked_reasons": [],
        "risk_flags": [],
        "conversation": [],
        "last_assistant_message": "",
        "notes": [],
        "launch_approved": False,
        "error": None,
        "recovery_attempts": 0,
        "turn_count": 0,
        "last_update_iso": utc_now_iso(),
    }


def _deep_update(target: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value
    return target


def ensure_state(state: dict[str, Any] | None) -> AdminOnboardingState:
    if not state:
        return _default_state()
    base = _default_state(session_id=str(state.get("session_id") or ""))
    _deep_update(base, state)
    if not base.get("last_update_iso"):
        base["last_update_iso"] = utc_now_iso()
    base["missing_fields"] = list_missing_fields(base)
    base["completion_score"] = calculate_completion(base)
    return base


def new_state(
    session_id: str | None = None,
    input_text: str = "",
    overrides: dict[str, Any] | None = None,
) -> AdminOnboardingState:
    state = _default_state(session_id=session_id)
    state["input_text"] = input_text
    if overrides:
        _deep_update(state, overrides)
    state["missing_fields"] = list_missing_fields(state)
    state["completion_score"] = calculate_completion(state)
    return state


def append_message(state: AdminOnboardingState, content: str, role: str = "assistant") -> None:
    message: MessageItem = {
        "role": role,
        "content": content.strip(),
        "at": utc_now_iso(),
    }
    state["conversation"].append(message)
    if role == "assistant":
        state["last_assistant_message"] = content.strip()


def append_user_message(state: AdminOnboardingState, content: str) -> None:
    text = (content or "").strip()
    if not text:
        return
    state["conversation"].append({"role": "user", "content": text, "at": utc_now_iso()})


def append_note(state: AdminOnboardingState, note: str) -> None:
    text = note.strip()
    if text and text not in state["notes"]:
        state["notes"].append(text)


def upsert_unique(values: list[str], new_items: list[str]) -> list[str]:
    found = {item.lower() for item in values}
    for item in new_items:
        clean = item.strip()
        if clean and clean.lower() not in found:
            values.append(clean)
            found.add(clean.lower())
    return values


def list_missing_fields(state: AdminOnboardingState) -> list[str]:
    org = state["organization"]
    admin = state["admin_profile"]

    missing: list[str] = []
    if not org.get("name"):
        missing.append("organization.name")
    if not org.get("industry"):
        missing.append("organization.industry")
    if not org.get("country"):
        missing.append("organization.country")
    if not org.get("size"):
        missing.append("organization.size")
    if not admin.get("full_name"):
        missing.append("admin_profile.full_name")
    if not admin.get("email"):
        missing.append("admin_profile.email")
    if not state.get("goals"):
        missing.append("goals")

    for key, done in state.get("required_documents", {}).items():
        if not done:
            missing.append(f"required_documents.{key}")

    return missing


def calculate_completion(state: AdminOnboardingState) -> float:
    required_profile_checks = [
        bool(state["organization"].get("name")),
        bool(state["organization"].get("industry")),
        bool(state["organization"].get("country")),
        bool(state["organization"].get("size")),
        bool(state["admin_profile"].get("full_name")),
        bool(state["admin_profile"].get("email")),
        bool(state.get("goals")),
    ]
    profile_done = sum(1 for check in required_profile_checks if check)
    docs = state.get("required_documents", {})
    docs_done = sum(1 for _, done in docs.items() if done)
    total = len(required_profile_checks) + max(len(docs), 1)
    score = (profile_done + docs_done) / total
    return round(score, 2)


def create_action_item(
    title: str,
    description: str,
    owner: str = "admin",
    status: str = "pending",
    priority: str = "medium",
    due_in_days: int = 3,
) -> ActionItem:
    return {
        "id": uuid.uuid4().hex[:8],
        "title": title.strip(),
        "description": description.strip(),
        "owner": owner,
        "status": status,
        "priority": priority,
        "due_in_days": int(due_in_days),
    }


def set_document_status(state: AdminOnboardingState, key: str, value: bool = True) -> None:
    if key in state["required_documents"]:
        state["required_documents"][key] = bool(value)


def extract_email(text: str) -> str | None:
    match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text or "")
    return match.group(0) if match else None


def extract_named_value(text: str, aliases: list[str]) -> str | None:
    if not text:
        return None
    for alias in aliases:
        escaped = re.escape(alias)
        pattern = rf"\b{escaped}\b\s*[:=]\s*([^\n,;]+)"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
        pattern = rf"\b{escaped}\b\s+is\s+([^\n,;]+)"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return None


def split_goals(text: str) -> list[str]:
    if not text:
        return []
    lowered = normalize_text(text)
    candidates: list[str] = []
    trigger_terms = ["goal", "goals", "objective", "objectives", "we want to", "i need to"]
    if any(term in lowered for term in trigger_terms):
        cleaned = re.sub(r"[\r\n]+", " ", text)
        parts = re.split(r"[.;]", cleaned)
        for part in parts:
            chunk = part.strip(" -")
            if len(chunk) < 5:
                continue
            if any(term in normalize_text(chunk) for term in trigger_terms):
                candidates.extend(
                    [segment.strip() for segment in re.split(r",| and ", chunk, flags=re.IGNORECASE) if segment.strip()]
                )
    return [goal for goal in candidates if len(goal) > 3][:6]
