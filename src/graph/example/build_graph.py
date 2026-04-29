from __future__ import annotations

from typing import Any

from .checkpoints import CheckpointStore, build_default_checkpoint_store
from .edges import (
    after_adaptive_planner,
    after_doubt_solver,
    after_exam_prep,
    after_onboarding,
    after_progress_tracker,
    after_recovery_mode,
    after_router,
    after_study_session,
    should_end,
)
from .nodes import NODE_HANDLERS
from .router import route_request_node
from .state import AdminOnboardingState, ensure_state, utc_now_iso


LANGGRAPH_AVAILABLE = False
LANGGRAPH_IMPORT_ERROR: Exception | None = None

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except Exception as exc:  # pragma: no cover - fallback path for broken environments
    END = "__end__"
    START = "__start__"
    LANGGRAPH_IMPORT_ERROR = exc


class LocalOnboardingGraph:
    def __init__(self, checkpoint_store: CheckpointStore | None = None, max_hops: int = 12) -> None:
        self.checkpoint_store = checkpoint_store or build_default_checkpoint_store(persist_to_file=False)
        self.max_hops = max_hops

    def _save_checkpoint(self, state: AdminOnboardingState) -> None:
        if self.checkpoint_store:
            self.checkpoint_store.save(state)

    def _run_node(self, node_name: str, state: AdminOnboardingState) -> AdminOnboardingState:
        if node_name == "router":
            updated = route_request_node(state)
        else:
            handler = NODE_HANDLERS.get(node_name)
            if handler is None:
                fallback = ensure_state(state)
                fallback["error"] = f"Unknown node: {node_name}"
                fallback["status"] = "error"
                fallback["current_node"] = "recovery_mode"
                return fallback
            updated = handler(state)
        normalized = ensure_state(updated)
        self._save_checkpoint(normalized)
        return normalized

    def _next_node(self, current_node: str, state: AdminOnboardingState) -> str:
        if current_node == "router":
            return after_router(state)
        if current_node == "onboarding":
            return after_onboarding(state)
        if current_node == "adaptive_planner":
            return after_adaptive_planner(state)
        if current_node == "doubt_solver":
            return after_doubt_solver(state)
        if current_node == "study_session":
            return after_study_session(state)
        if current_node == "exam_prep":
            return after_exam_prep(state)
        if current_node == "progress_tracker":
            return after_progress_tracker(state)
        if current_node == "recovery_mode":
            return after_recovery_mode(state)
        return "__end__"

    def invoke(self, state: dict[str, Any]) -> AdminOnboardingState:
        next_state = ensure_state(state)
        current_node = "router"
        hops = 0
        pause_statuses = {"needs_input", "ready_for_launch", "completed", "blocked"}

        while hops < self.max_hops:
            next_state = self._run_node(current_node, next_state)

            if current_node != "router" and next_state.get("status") in pause_statuses:
                next_state["next_node"] = "__end__"
                if next_state.get("status") == "completed":
                    next_state["current_node"] = "end"
                else:
                    next_state["current_node"] = current_node
                next_state["last_update_iso"] = utc_now_iso()
                self._save_checkpoint(next_state)
                return next_state

            following = self._next_node(current_node, next_state)
            next_state["next_node"] = following

            if following == "__end__" or should_end(next_state):
                next_state["current_node"] = "end"
                if next_state.get("status") not in {"completed", "blocked"}:
                    next_state["status"] = "completed"
                next_state["last_update_iso"] = utc_now_iso()
                self._save_checkpoint(next_state)
                return next_state

            next_state["current_node"] = following
            current_node = following
            hops += 1

        next_state["error"] = "Graph reached maximum hops without termination."
        next_state["status"] = "error"
        next_state["current_node"] = "recovery_mode"
        next_state["last_update_iso"] = utc_now_iso()
        self._save_checkpoint(next_state)
        return next_state

    def resume(self, session_id: str, input_text: str) -> AdminOnboardingState:
        restored = self.checkpoint_store.load(session_id) if self.checkpoint_store else None
        state = ensure_state(restored or {"session_id": session_id})
        state["input_text"] = input_text
        return self.invoke(state)


def _compile_langgraph() -> Any:
    graph = StateGraph(AdminOnboardingState)
    graph.add_node("router", route_request_node)
    graph.add_node("onboarding", NODE_HANDLERS["onboarding"])
    graph.add_node("adaptive_planner", NODE_HANDLERS["adaptive_planner"])
    graph.add_node("doubt_solver", NODE_HANDLERS["doubt_solver"])
    graph.add_node("study_session", NODE_HANDLERS["study_session"])
    graph.add_node("exam_prep", NODE_HANDLERS["exam_prep"])
    graph.add_node("progress_tracker", NODE_HANDLERS["progress_tracker"])
    graph.add_node("recovery_mode", NODE_HANDLERS["recovery_mode"])

    graph.add_edge(START, "router")

    graph.add_conditional_edges(
        "router",
        after_router,
        {
            "onboarding": "onboarding",
            "adaptive_planner": "adaptive_planner",
            "doubt_solver": "doubt_solver",
            "study_session": "study_session",
            "exam_prep": "exam_prep",
            "progress_tracker": "progress_tracker",
            "recovery_mode": "recovery_mode",
        },
    )
    graph.add_conditional_edges(
        "onboarding",
        after_onboarding,
        {
            "adaptive_planner": "adaptive_planner",
            "doubt_solver": "doubt_solver",
            "study_session": "study_session",
            "recovery_mode": "recovery_mode",
        },
    )
    graph.add_conditional_edges(
        "adaptive_planner",
        after_adaptive_planner,
        {
            "progress_tracker": "progress_tracker",
            "exam_prep": "exam_prep",
            "recovery_mode": "recovery_mode",
        },
    )
    graph.add_conditional_edges(
        "doubt_solver",
        after_doubt_solver,
        {
            "progress_tracker": "progress_tracker",
            "recovery_mode": "recovery_mode",
        },
    )
    graph.add_conditional_edges(
        "study_session",
        after_study_session,
        {
            "progress_tracker": "progress_tracker",
            "recovery_mode": "recovery_mode",
        },
    )
    graph.add_conditional_edges(
        "exam_prep",
        after_exam_prep,
        {
            "progress_tracker": "progress_tracker",
            "recovery_mode": "recovery_mode",
            "__end__": END,
        },
    )
    graph.add_conditional_edges(
        "progress_tracker",
        after_progress_tracker,
        {
            "onboarding": "onboarding",
            "adaptive_planner": "adaptive_planner",
            "doubt_solver": "doubt_solver",
            "study_session": "study_session",
            "exam_prep": "exam_prep",
            "recovery_mode": "recovery_mode",
            "__end__": END,
        },
    )
    graph.add_conditional_edges(
        "recovery_mode",
        after_recovery_mode,
        {
            "onboarding": "onboarding",
            "__end__": END,
        },
    )
    return graph.compile()


def create_onboarding_graph(
    checkpoint_store: CheckpointStore | None = None,
    prefer_file_checkpoints: bool = False,
    force_local: bool = False,
) -> Any:
    store = checkpoint_store or build_default_checkpoint_store(persist_to_file=prefer_file_checkpoints)
    if force_local or not LANGGRAPH_AVAILABLE:
        return LocalOnboardingGraph(checkpoint_store=store)
    try:
        return _compile_langgraph()
    except Exception:
        return LocalOnboardingGraph(checkpoint_store=store)


def get_langgraph_import_error() -> Exception | None:
    return LANGGRAPH_IMPORT_ERROR
