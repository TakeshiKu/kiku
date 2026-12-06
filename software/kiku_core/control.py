from __future__ import annotations

import re
from typing import Optional

from .models import (
    Audience,
    InitiativeMode,
    InterceptAction,
    InterceptResult,
    OperationalState,
    PresenceMode,
    SpeakerRole,
)

# Strict noise ordering: automation may only transition to a LOWER rank.
_NOISE_RANK = {
    PresenceMode.OFF: 0,
    PresenceMode.SILENT: 1,
    PresenceMode.DUTY: 2,
    PresenceMode.SPARRING: 3,
}

_FORGET_RE = re.compile(
    r"(?:^|\b)(?:кику[, ]+)?(?:забудь|убери из памяти|скрой из памяти)\s+(?:про\s+|о\s+|обо\s+)?(.+)",
    re.IGNORECASE,
)

_MODE_MAP = {
    "выключись": PresenceMode.OFF,
    "выкл": PresenceMode.OFF,
    "тишина": PresenceMode.SILENT,
    "режим тишины": PresenceMode.SILENT,
    "дежурный режим": PresenceMode.DUTY,
    "дежурный": PresenceMode.DUTY,
    "включись": PresenceMode.DUTY,
    "давай поболтаем": PresenceMode.SPARRING,
    "режим спарринга": PresenceMode.SPARRING,
    "штурман": PresenceMode.SPARRING,
}


class ControlPlane:
    """Deterministic code-only owner control plane ('Hand on the Pulse').

    Not an LLM agent: executes before any memory retrieval or model invocation.
    """

    def __init__(
        self,
        presence_mode: PresenceMode = PresenceMode.DUTY,
        initiative_mode: InitiativeMode = InitiativeMode.REACTIVE,
        audience: Audience = Audience.OWNER,
    ) -> None:
        self.presence_mode = presence_mode
        self.initiative_mode = initiative_mode
        self.audience = audience
        self.operational_state = OperationalState.CALM
        self.contour_version: int = 1
        self._suppress_next_write: bool = False

    def set_presence_mode(self, mode: PresenceMode, actor: SpeakerRole) -> bool:
        if actor != SpeakerRole.OWNER:
            return False
        self.presence_mode = mode
        if mode == PresenceMode.OFF:
            self.operational_state = OperationalState.CALM
        self.contour_version += 1
        return True

    def try_lower_noise_by_automation(self, target_mode: PresenceMode) -> bool:
        """Automation can ONLY lower noise (e.g. DUTY -> SILENT), never raise it."""
        if _NOISE_RANK[target_mode] >= _NOISE_RANK[self.presence_mode]:
            return False
        self.presence_mode = target_mode
        return True

    def set_initiative_mode(self, mode: InitiativeMode, actor: SpeakerRole) -> bool:
        if actor != SpeakerRole.OWNER:
            return False
        self.initiative_mode = mode
        return True

    def set_audience(self, audience: Audience, actor: SpeakerRole) -> bool:
        if actor != SpeakerRole.OWNER:
            return False
        self.audience = audience
        self.contour_version += 1
        return True

    def set_operational_state(self, state: OperationalState) -> None:
        self.operational_state = state

    def can_write(self, speaker_role: SpeakerRole) -> bool:
        """Strict write gate: ZERO writes in OFF or GUEST mode."""
        if self._suppress_next_write:
            return False
        if self.presence_mode == PresenceMode.OFF:
            return False
        if self.audience == Audience.GUEST:
            return False
        if self.audience == Audience.INNER_CIRCLE:
            return speaker_role in {SpeakerRole.OWNER, SpeakerRole.INNER_CIRCLE}
        return speaker_role == SpeakerRole.OWNER

    def allowed_write_visibility(self, speaker_role: SpeakerRole) -> Optional[Audience]:
        if not self.can_write(speaker_role):
            return None
        if self.audience == Audience.INNER_CIRCLE:
            return Audience.INNER_CIRCLE
        return Audience.OWNER

    def can_log_failure(self, speaker_role: SpeakerRole = SpeakerRole.OWNER) -> bool:
        """No DB writes at all (including failure_events) in OFF/GUEST or from non-owners."""
        return (
            speaker_role == SpeakerRole.OWNER
            and self.presence_mode != PresenceMode.OFF
            and self.audience != Audience.GUEST
        )

    def can_speak_proactively(self) -> bool:
        if self.initiative_mode != InitiativeMode.PROACTIVE:
            return False
        if self.presence_mode in {PresenceMode.OFF, PresenceMode.SILENT}:
            return False
        if self.audience == Audience.GUEST:
            return False
        return True

    def consume_write_suppression(self) -> None:
        self._suppress_next_write = False

    def process_input(self, text: str, speaker_role: SpeakerRole) -> InterceptResult:
        """Deterministic pre-LLM intercept for mode switches, guest lock, and draft stop-words."""
        cleaned = text.strip()
        low = cleaned.lower().strip(" .!?")
        low_no_wake = re.sub(r"^кику[,:\s]+", "", low).strip()

        # 0. When PresenceMode.OFF, ONLY owner wake/mode switch is accepted; everything else is silent & no-op.
        if self.presence_mode == PresenceMode.OFF:
            if low_no_wake in _MODE_MAP and _MODE_MAP[low_no_wake] != PresenceMode.OFF:
                if speaker_role != SpeakerRole.OWNER:
                    return InterceptResult(action=InterceptAction.DENIED, message="", record_allowed=False)
                target = _MODE_MAP[low_no_wake]
                self.set_presence_mode(target, actor=speaker_role)
                return InterceptResult(
                    action=InterceptAction.SWITCH_MODE,
                    message=f"Режим: {target.value}.",
                    record_allowed=False,
                )
            return InterceptResult(action=InterceptAction.STOP_SPEAKING, message="", record_allowed=False)

        # 1. Mode / audience / initiative switches (OWNER ONLY)
        if low_no_wake in _MODE_MAP:
            if speaker_role != SpeakerRole.OWNER:
                return InterceptResult(
                    action=InterceptAction.DENIED,
                    message="Менять режим может только владелец.",
                    record_allowed=False,
                )
            target = _MODE_MAP[low_no_wake]
            self.set_presence_mode(target, actor=speaker_role)
            return InterceptResult(
                action=InterceptAction.SWITCH_MODE,
                message="" if target == PresenceMode.OFF else f"Режим: {target.value}.",
                record_allowed=False,
            )

        if low_no_wake in {"у нас гости", "гости", "гостевой режим"}:
            if speaker_role != SpeakerRole.OWNER:
                return InterceptResult(
                    action=InterceptAction.DENIED,
                    message="Гостевой режим переключает только владелец.",
                    record_allowed=False,
                )
            self.set_audience(Audience.GUEST, actor=speaker_role)
            return InterceptResult(
                action=InterceptAction.SWITCH_AUDIENCE,
                message="Гостевой режим включён: личное закрыто, запись остановлена.",
                record_allowed=False,
            )

        if low_no_wake in {"гости ушли", "мы одни", "обычный режим"}:
            if speaker_role != SpeakerRole.OWNER:
                return InterceptResult(
                    action=InterceptAction.DENIED,
                    message="Снять гостевой режим может только владелец.",
                    record_allowed=False,
                )
            self.set_audience(Audience.OWNER, actor=speaker_role)
            return InterceptResult(
                action=InterceptAction.SWITCH_AUDIENCE,
                message="Возвращён обычный режим владельца.",
                record_allowed=False,
            )

        if low_no_wake in {"проактивный режим", "проактивный"}:
            if speaker_role != SpeakerRole.OWNER:
                return InterceptResult(
                    action=InterceptAction.DENIED,
                    message="Переключать инициативу может только владелец.",
                    record_allowed=False,
                )
            self.set_initiative_mode(InitiativeMode.PROACTIVE, actor=speaker_role)
            return InterceptResult(
                action=InterceptAction.SWITCH_INITIATIVE,
                message="Инициатива: проактивный режим.",
                record_allowed=False,
            )

        if low_no_wake in {"реактивный режим", "реактивный"}:
            if speaker_role != SpeakerRole.OWNER:
                return InterceptResult(
                    action=InterceptAction.DENIED,
                    message="Переключать инициативу может только владелец.",
                    record_allowed=False,
                )
            self.set_initiative_mode(InitiativeMode.REACTIVE, actor=speaker_role)
            return InterceptResult(
                action=InterceptAction.SWITCH_INITIATIVE,
                message="Инициатива: реактивный режим (только по запросу).",
                record_allowed=False,
            )

        # 2. Soft quarantine forgetting (OWNER ONLY, strictly blocked in GUEST mode -> zero DB writes)
        m_forget = _FORGET_RE.search(cleaned)
        if m_forget:
            if speaker_role != SpeakerRole.OWNER or self.audience == Audience.GUEST:
                return InterceptResult(
                    action=InterceptAction.DENIED,
                    message="Скрывать записи из памяти может только владелец вне гостевого режима.",
                    record_allowed=False,
                )
            query = m_forget.group(1).strip(" .!?")
            return InterceptResult(
                action=InterceptAction.QUARANTINE_FACT,
                target_query=query,
                record_allowed=False,
            )

        # 3. Draft 2-second stop / repair commands (subject to live tuning on desk)
        if low_no_wake in {"стоп", "тихо", "хватит", "замри"}:
            self.operational_state = OperationalState.CALM
            return InterceptResult(
                action=InterceptAction.STOP_SPEAKING,
                message="",
                record_allowed=False,
            )

        if low_no_wake in {"мимо", "не туда", "не про это"}:
            return InterceptResult(
                action=InterceptAction.REPAIR_MISS,
                message="Понял, снял.",
                record_allowed=False,
            )

        if low_no_wake in {"короче", "сжато"}:
            return InterceptResult(
                action=InterceptAction.SHORTEN,
                message="Ок, коротко.",
                record_allowed=False,
            )

        if low_no_wake in {"не пиши это", "без записи", "это не запоминай"}:
            self._suppress_next_write = True
            return InterceptResult(
                action=InterceptAction.NO_RECORD,
                message="Принято, без записи.",
                record_allowed=False,
            )

        if low_no_wake in {
            "почему ты так ответил",
            "почему так ответил",
            "рентген ответа",
            "разбор последнего ответа",
        }:
            if speaker_role != SpeakerRole.OWNER or self.audience == Audience.GUEST:
                return InterceptResult(
                    action=InterceptAction.DENIED,
                    message="Технический слепок доступен только владельцу вне гостевого режима.",
                    record_allowed=False,
                )
            return InterceptResult(
                action=InterceptAction.EXPLAIN_LAST_TURN,
                record_allowed=False,
            )

        return InterceptResult(
            action=InterceptAction.PASS_THROUGH,
            record_allowed=self.can_write(speaker_role),
        )
