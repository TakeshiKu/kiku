"""Kiku -> Vasya background worker orchestration contract with two-phase confirmation and anti-spam."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from .models import Audience, PresenceMode, SpeakerRole


class TaskStatus(str, Enum):
    DRAFT_AWAITING_CONFIRM = "draft_awaiting_confirm"
    RUNNING = "running"
    NEEDS_DECISION = "needs_decision"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class TaskPassport:
    task_id: str
    goal: str
    project_id: str
    branch: str
    boundaries: str
    reversible: bool
    created_at: str
    status: TaskStatus = TaskStatus.DRAFT_AWAITING_CONFIRM
    owner_confirmed: bool = False
    physical_touch_confirmed: bool = False
    latest_summary: str = ""

    def read_back_prompt(self) -> str:
        rev_tag = "обратимо в ветке" if self.reversible else "НЕОБРАТИМО (нужно касание/кнопка)"
        return (
            f"Задача {self.task_id} для Васи [{self.project_id}, ветка {self.branch}, {rev_tag}]: "
            f"{self.goal}. Границы: {self.boundaries}. Подтверждаешь запуск?"
        )


class VasyaOrchestrator:
    """Deterministic gatekeeper & quiet status tracker for background coding/server agents ('Vasya')."""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskPassport] = {}

    def draft_task(
        self,
        *,
        goal: str,
        project_id: str,
        branch: str = "feat/vasya-task",
        boundaries: str = "не трогать main и прод без ревью",
        reversible: bool = True,
        actor: SpeakerRole = SpeakerRole.OWNER,
        audience: Audience = Audience.OWNER,
        presence_mode: PresenceMode = PresenceMode.DUTY,
    ) -> TaskPassport:
        if actor != SpeakerRole.OWNER or audience == Audience.GUEST or presence_mode == PresenceMode.OFF:
            raise PermissionError("Ставить задачи Васе может только владелец вне гостевого режима и режима Выкл.")
        if not goal.strip() or not project_id.strip():
            raise ValueError("TaskPassport requires non-empty goal and project_id.")
        tid = f"vasya_{uuid.uuid4().hex[:8]}"
        passport = TaskPassport(
            task_id=tid,
            goal=goal.strip(),
            project_id=project_id.strip(),
            branch=branch.strip(),
            boundaries=boundaries.strip(),
            reversible=reversible,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._tasks[tid] = passport
        return passport

    def confirm_and_launch(
        self,
        task_id: str,
        *,
        actor: SpeakerRole,
        audience: Audience = Audience.OWNER,
        presence_mode: PresenceMode = PresenceMode.DUTY,
        oral_confirmed: bool = False,
        physical_touch_or_button: bool = False,
    ) -> TaskPassport:
        """Enforce ADR-0032 §5 reversibility rule: voice read-back for reversible, button/touch for irreversible."""
        if actor != SpeakerRole.OWNER or audience == Audience.GUEST or presence_mode == PresenceMode.OFF:
            raise PermissionError("Подтверждать запуск задачи может только владелец вне гостевого режима и режима Выкл.")
        task = self._tasks[task_id]
        if task.status != TaskStatus.DRAFT_AWAITING_CONFIRM:
            raise ValueError(f"Task {task_id} cannot be launched from status {task.status.value}.")
        if task.reversible:
            if not (oral_confirmed or physical_touch_or_button):
                raise PermissionError("Обратимая задача требует устного подтверждения сути владельцем.")
        else:
            if not physical_touch_or_button:
                raise PermissionError("Необратимое действие запрещено запускать только голосом: нужно касание/кнопка.")
        updated = replace(
            task,
            owner_confirmed=True,
            physical_touch_confirmed=physical_touch_or_button,
            status=TaskStatus.RUNNING,
            latest_summary="Запущено исполнителю",
        )
        self._tasks[task_id] = updated
        return updated

    def record_worker_event(
        self,
        task_id: str,
        *,
        new_status: TaskStatus,
        summary: str,
    ) -> Optional[str]:
        """Update confirmed task state and return notification ONLY on decision forks, failures, or completion."""
        task = self._tasks[task_id]
        if not task.owner_confirmed or task.status == TaskStatus.DRAFT_AWAITING_CONFIRM:
            raise PermissionError(f"Task {task_id} has not been confirmed by owner and cannot receive worker events.")
        updated = replace(task, status=new_status, latest_summary=summary.strip())
        self._tasks[task_id] = updated
        if new_status == TaskStatus.RUNNING:
            return None
        if new_status == TaskStatus.NEEDS_DECISION:
            return f"Вася ждёт решения по {updated.project_id} ({updated.task_id}): {updated.latest_summary}"
        if new_status == TaskStatus.FAILED:
            return f"Сбой задачи Васи по {updated.project_id} ({updated.task_id}): {updated.latest_summary}"
        if new_status == TaskStatus.DONE:
            return f"Вася завершил задачу по {updated.project_id} ({updated.branch}): {updated.latest_summary}"
        return None

    def get_task(self, task_id: str) -> Optional[TaskPassport]:
        return self._tasks.get(task_id)

    def active_visor_badges(self) -> list[dict[str, str]]:
        """Silent status badges for visor display."""
        return [
            {
                "task_id": t.task_id,
                "project_id": t.project_id,
                "status": t.status.value,
                "summary": t.latest_summary,
            }
            for t in self._tasks.values()
            if t.status in {TaskStatus.RUNNING, TaskStatus.NEEDS_DECISION}
        ]
