from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class PresenceMode(str, Enum):
    OFF = "off"
    SILENT = "silent"
    DUTY = "duty"
    SPARRING = "sparring"


class InitiativeMode(str, Enum):
    REACTIVE = "reactive"
    PROACTIVE = "proactive"


class Audience(str, Enum):
    OWNER = "owner"
    INNER_CIRCLE = "inner_circle"
    GUEST = "guest"


class SpeakerRole(str, Enum):
    OWNER = "owner"
    INNER_CIRCLE = "inner_circle"
    GUEST = "guest"


class OperationalState(str, Enum):
    CALM = "calm"
    SEARCHING = "searching"
    ALERT = "alert"
    AWAITING_DECISION = "awaiting_decision"


class InterceptAction(str, Enum):
    PASS_THROUGH = "pass_through"
    SWITCH_MODE = "switch_mode"
    SWITCH_INITIATIVE = "switch_initiative"
    SWITCH_AUDIENCE = "switch_audience"
    STOP_SPEAKING = "stop_speaking"
    REPAIR_MISS = "repair_miss"
    SHORTEN = "shorten"
    NO_RECORD = "no_record"
    QUARANTINE_FACT = "quarantine_fact"
    EXPLAIN_LAST_TURN = "explain_last_turn"
    DENIED = "denied"


class FactOrigin(str, Enum):
    OWNER_DIRECT = "owner_direct"
    CANON_DOC = "canon_doc"
    DISPUTE_PAIR = "dispute_pair"
    EXTERNAL_UNTRUSTED = "external_untrusted"
    OBSERVATION = "observation"


class MemoryType(str, Enum):
    PROJECT_CONSTRAINT = "project_constraint"
    FACT = "fact"
    PREFERENCE = "preference"
    AUTOBIOGRAPHICAL = "autobiographical"
    LESSON = "lesson"
    PROSPECTIVE = "prospective"


class MemoryShelf(str, Enum):
    ANCHOR = "anchor"
    ACTIVE = "active"
    ARCHIVE = "archive"


class MemoryPermission(str, Enum):
    RETAIN_ONLY = "retain_only"
    USE_IMPLICITLY = "use_implicitly"
    MENTION_EXPLICITLY = "mention_explicitly"


class RetrievalStatus(str, Enum):
    EXACT_MATCH = "exact_match"
    CONFLICT_OR_SUPERSEDED = "conflict_or_superseded"
    PARTIAL_ENTITY_MISS = "partial_entity_miss"
    ABSTAIN = "abstain"


class SearchDepth(str, Enum):
    FAST = "fast"
    DEEP = "deep"


@dataclass(frozen=True)
class InterceptResult:
    action: InterceptAction
    message: str = ""
    target_query: Optional[str] = None
    record_allowed: bool = True


@dataclass(frozen=True)
class FactRecord:
    fact_id: str
    episode_id: str
    subject: str
    claim_summary: str
    verbatim_span: str
    assistant_caveat: Optional[str]
    origin: FactOrigin
    memory_type: MemoryType
    shelf: MemoryShelf
    permission: MemoryPermission
    visibility: Audience
    valid_from: str
    valid_until: Optional[str]
    superseded_by: Optional[str]
    quarantined_at: Optional[str]
    score: float = 0.0
    partial_neighbor: bool = False
    attribute: Optional[str] = None
    attribute_value: Optional[str] = None


@dataclass(frozen=True)
class RetrievalResult:
    status: RetrievalStatus
    items: list[FactRecord] = field(default_factory=list)
    depth: SearchDepth = SearchDepth.FAST
    elapsed_ms: float = 0.0
    missing_subject_lemmas: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class QuarantineResult:
    quarantined_fact_id: Optional[str] = None
    ambiguous_candidates: list[FactRecord] = field(default_factory=list)
    message: str = ""


@dataclass(frozen=True)
class InnerCirclePerson:
    person_id: str
    name: str
    relation: str
    consent_noted: bool
    shared_notes: str


@dataclass(frozen=True)
class AssembledContext:
    profile_name: str
    static_system: str
    dynamic_tail: str
    user_message: str
    retrieval: RetrievalResult


@dataclass(frozen=True)
class DraftFact:
    subject: str
    claim_summary: str
    verbatim_span: str
    memory_type: MemoryType = MemoryType.FACT
    permission: MemoryPermission = MemoryPermission.MENTION_EXPLICITLY
    assistant_caveat: Optional[str] = None
    attribute: Optional[str] = None
    attribute_value: Optional[str] = None


@dataclass(frozen=True)
class TurnTrace:
    timestamp: str
    channel: str
    presence_mode: str
    audience: str
    selected_tier: str
    routing_reason: str
    budget_capped: bool
    degraded_offline: bool
    remaining_deep_calls: int
    remaining_deep_tokens: int
    retrieval_status: str
    retrieved_fact_ids: tuple[str, ...]
    elapsed_ms: float

    def format_xray(self) -> str:
        facts_str = ", ".join(self.retrieved_fact_ids) if self.retrieved_fact_ids else "нет"
        flags: list[str] = []
        if self.budget_capped:
            flags.append("сработал дневной лимит бюджета")
        if self.degraded_offline:
            flags.append("аварийный локальный резерв")
        flag_note = f" | Флаги: {', '.join(flags)}" if flags else ""
        return (
            f"Слепок хода ({self.elapsed_ms:.1f} мс): канал={self.channel}, режим={self.presence_mode}, "
            f"аудитория={self.audience} | Модель={self.selected_tier} ({self.routing_reason}), "
            f"остаток квоты deep={self.remaining_deep_calls} выз./{self.remaining_deep_tokens} ток.{flag_note} | "
            f"Память={self.retrieval_status} [{facts_str}]."
        )


@dataclass(frozen=True)
class TurnResult:
    reply: str
    intercept: InterceptResult
    context: Optional[AssembledContext] = None
    wrote_episode_id: Optional[str] = None
    quarantine_result: Optional[QuarantineResult] = None
    spoken_reply: str = ""
    visual_card: Optional[str] = None
    trace: Optional[TurnTrace] = None
