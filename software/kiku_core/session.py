"""Cross-channel ActiveConversationThread and two-channel output splitter (ears vs eyes)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from .models import Audience, PresenceMode

VOICE_CHANNELS = frozenset({"desk_voice", "voice", "earbud", "head_v1"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


@dataclass(frozen=True)
class ThreadExchange:
    occurred_at: datetime
    channel: str
    speaker_label: str
    user_message: str
    spoken_reply: str


class ActiveConversationThread:
    """Unified hot conversation window shared across desk voice, Telegram, and Mac chat.

    Strictly isolates owner turns from guest/OFF modes and flushes immediately on quarantine ('forget').
    """

    def __init__(self, *, ttl_minutes: int = 20, max_turns: int = 6) -> None:
        self.ttl_minutes = ttl_minutes
        self.max_turns = max_turns
        self._owner_turns: list[ThreadExchange] = []
        self._inner_circle_turns: dict[str, list[ThreadExchange]] = {}

    def invalidate_all(self) -> None:
        """Flush hot conversation buffers (required by ADR-0032 §4 on quarantine/delete or OFF switch)."""
        self._owner_turns.clear()
        self._inner_circle_turns.clear()

    def invalidate_person(self, speaker_name: str) -> None:
        self._inner_circle_turns.pop(speaker_name.strip().lower(), None)

    def _prune(self, turns: list[ThreadExchange], now: datetime) -> list[ThreadExchange]:
        cutoff = now - timedelta(minutes=self.ttl_minutes)
        fresh = [t for t in turns if t.occurred_at >= cutoff]
        return fresh[-self.max_turns :]

    def record_exchange(
        self,
        *,
        audience: Audience,
        presence_mode: PresenceMode = PresenceMode.DUTY,
        channel: str,
        user_message: str,
        spoken_reply: str,
        speaker_name: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> None:
        if audience == Audience.GUEST or presence_mode == PresenceMode.OFF:
            return
        dt = now or datetime.now(timezone.utc)
        label = "Вл" if audience == Audience.OWNER else (speaker_name or "Свой круг").strip()
        ex = ThreadExchange(
            occurred_at=dt,
            channel=channel,
            speaker_label=label,
            user_message=user_message.strip(),
            spoken_reply=spoken_reply.strip(),
        )
        if audience == Audience.OWNER:
            self._owner_turns = self._prune(self._owner_turns, dt)
            self._owner_turns.append(ex)
            self._owner_turns = self._owner_turns[-self.max_turns :]
        elif audience == Audience.INNER_CIRCLE and speaker_name:
            key = speaker_name.strip().lower()
            bucket = self._prune(self._inner_circle_turns.get(key, []), dt)
            bucket.append(ex)
            self._inner_circle_turns[key] = bucket[-self.max_turns :]

    def format_recent(
        self,
        *,
        audience: Audience,
        presence_mode: PresenceMode = PresenceMode.DUTY,
        speaker_name: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> str:
        """Return compact recent thread lines for `dynamic_tail` (empty in GUEST or OFF mode)."""
        if audience == Audience.GUEST or presence_mode == PresenceMode.OFF:
            return ""
        dt = now or datetime.now(timezone.utc)
        if audience == Audience.OWNER:
            self._owner_turns = self._prune(self._owner_turns, dt)
            turns = self._owner_turns
        elif audience == Audience.INNER_CIRCLE and speaker_name:
            key = speaker_name.strip().lower()
            turns = self._prune(self._inner_circle_turns.get(key, []), dt)
            self._inner_circle_turns[key] = turns
        else:
            turns = []

        if not turns:
            return ""
        lines = ["Активная нить диалога (межканальная):"]
        for t in turns:
            lines.append(f"- [{t.channel}] {t.speaker_label}: {t.user_message} -> Кику: {t.spoken_reply}")
        return "\n".join(lines)


def split_spoken_and_visual(
    raw_reply: str,
    *,
    channel: str = "desk_voice",
    presence_mode: PresenceMode = PresenceMode.DUTY,
    max_spoken_sentences: int = 3,
) -> tuple[str, Optional[str]]:
    """Split model output into a crisp 1-3 sentence spoken summary and an optional visual card."""
    text = raw_reply.strip()
    if not text:
        return "", None

    has_code_or_table = "```" in text or ("\n|" in text and "| ---" in text) or "\n- " in text or "\n1." in text

    plain = re.sub(r"```.*?```", "", text, flags=re.S).strip()
    plain_lines = [
        ln.strip(" -*#")
        for ln in plain.splitlines()
        if ln.strip() and not ln.strip().startswith("|")
    ]
    plain_joined = " ".join(plain_lines)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(plain_joined) if s.strip()]

    is_voice_surface = channel in VOICE_CHANNELS or presence_mode == PresenceMode.DUTY
    if not is_voice_surface and not has_code_or_table and len(sentences) <= max_spoken_sentences:
        return text, None

    if has_code_or_table or len(sentences) > max_spoken_sentences:
        head = " ".join(sentences[:max_spoken_sentences]).strip()
        if not head:
            head = "Подробную карточку отправил на экран."
        elif has_code_or_table and len(sentences) <= max_spoken_sentences:
            head = f"{head} Полные детали вывел в карточку."
        return head, text

    return text, None
