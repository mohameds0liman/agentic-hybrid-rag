from .adaptive_planner import run_adaptive_planner_node
from .doubt_solver import run_doubt_solver_node
from .exam_prep import run_exam_prep_node
from .onboarding import run_onboarding_node
from .progress_tracker import run_progress_tracker_node
from .recovery_mode import run_recovery_mode_node
from .study_session import run_study_session_node

NODE_HANDLERS = {
    "onboarding": run_onboarding_node,
    "adaptive_planner": run_adaptive_planner_node,
    "doubt_solver": run_doubt_solver_node,
    "study_session": run_study_session_node,
    "exam_prep": run_exam_prep_node,
    "progress_tracker": run_progress_tracker_node,
    "recovery_mode": run_recovery_mode_node,
}

__all__ = [
    "NODE_HANDLERS",
    "run_onboarding_node",
    "run_adaptive_planner_node",
    "run_doubt_solver_node",
    "run_study_session_node",
    "run_exam_prep_node",
    "run_progress_tracker_node",
    "run_recovery_mode_node",
]
