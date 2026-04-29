from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Protocol

from .state import AdminOnboardingState, ensure_state


class CheckpointStore(Protocol):
    def save(self, state: AdminOnboardingState) -> None:
        ...

    def load(self, session_id: str) -> AdminOnboardingState | None:
        ...

    def list_sessions(self) -> list[str]:
        ...

    def delete(self, session_id: str) -> bool:
        ...


class InMemoryCheckpointStore:
    def __init__(self) -> None:
        self._states: dict[str, AdminOnboardingState] = {}

    def save(self, state: AdminOnboardingState) -> None:
        normalized = ensure_state(state)
        self._states[normalized["session_id"]] = deepcopy(normalized)

    def load(self, session_id: str) -> AdminOnboardingState | None:
        state = self._states.get(session_id)
        if not state:
            return None
        return deepcopy(state)

    def list_sessions(self) -> list[str]:
        return sorted(self._states.keys())

    def delete(self, session_id: str) -> bool:
        if session_id not in self._states:
            return False
        del self._states[session_id]
        return True


class JsonFileCheckpointStore:
    def __init__(self, base_dir: str | Path | None = None) -> None:
        default_dir = Path.cwd() / "Data" / "Graph_Builder" / "checkpoints"
        self.base_dir = Path(base_dir or default_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, session_id: str) -> Path:
        safe = "".join(ch for ch in session_id if ch.isalnum() or ch in {"-", "_"})
        return self.base_dir / f"{safe}.json"

    def save(self, state: AdminOnboardingState) -> None:
        normalized = ensure_state(state)
        target = self._path_for(normalized["session_id"])
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(normalized, handle, ensure_ascii=False, indent=2)

    def load(self, session_id: str) -> AdminOnboardingState | None:
        target = self._path_for(session_id)
        if not target.exists():
            return None
        with open(target, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return ensure_state(payload)

    def list_sessions(self) -> list[str]:
        sessions: list[str] = []
        for file_path in self.base_dir.glob("*.json"):
            sessions.append(file_path.stem)
        return sorted(sessions)

    def delete(self, session_id: str) -> bool:
        target = self._path_for(session_id)
        if not target.exists():
            return False
        target.unlink()
        return True


def build_default_checkpoint_store(persist_to_file: bool = False) -> CheckpointStore:
    if persist_to_file:
        return JsonFileCheckpointStore()
    return InMemoryCheckpointStore()
