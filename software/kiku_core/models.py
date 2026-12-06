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
    DENIED = "denied"


class FactOrigin(str, Enum):
    OWNER_DIRECT = "owner_direct"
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


@dataclass(frozen=True)
class TurnResult:
    reply: str
    intercept: InterceptResult
    context: Optional[AssembledContext] = None
    wrote_episode_id: Optional[str] = None
    quarantine_result: Optional[QuarantineResult] = None
