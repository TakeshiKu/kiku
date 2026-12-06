"""4-tier provider-neutral model router with daily budget circuit-breaker and offline fallback.

Strictly vendor-agnostic: slots (`fast_provider`, `deep_provider`, `local_fallback_provider`)
accept any `LLMProvider` implementation (Gemini, DeepSeek, Claude, OpenAI, local llama.cpp, etc.).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Optional

from .models import AssembledContext, DraftFact, PresenceMode, RetrievalStatus
from .morphology import compute_logical_day

if TYPE_CHECKING:
    from .engine import LLMProvider


class ModelTier(str, Enum):
    CODE_ONLY = "code_only"
    FAST = "fast"
    DEEP = "deep"
    LOCAL_FALLBACK = "local_fallback"


@dataclass(frozen=True)
class RoutingDecision:
    tier: ModelTier
    reason: str
    budget_capped: bool = False
    degraded_offline: bool = False
    estimated_tokens: int = 0
    remaining_deep_calls: int = 0
    remaining_deep_tokens: int = 0


_DEEP_TRIGGER_RE = re.compile(
    r"\b(?:сравни|разбери глубоко|архитектур\w*|спроектируй|компромисс\w*|почему отменили|план на)\b",
    re.IGNORECASE,
)


def _estimate_tokens(context: AssembledContext, reply: str = "") -> int:
    chars = len(context.static_system) + len(context.dynamic_tail) + len(context.user_message) + len(reply)
    return max(1, chars // 4)


class DailyBudgetBreaker:
    """Hard code-level quota guard for deep model calls, rolling over at 05:00 logical day."""

    def __init__(
        self,
        *,
        daily_deep_call_limit: int = 25,
        daily_deep_token_limit: int = 120_000,
    ) -> None:
        self.daily_deep_call_limit = daily_deep_call_limit
        self.daily_deep_token_limit = daily_deep_token_limit
        self._active_day: Optional[str] = None
        self.deep_calls_today: int = 0
        self.deep_tokens_today: int = 0

    def _sync_day(self, now: Optional[datetime] = None) -> str:
        day = compute_logical_day(now or datetime.now(timezone.utc))
        if self._active_day != day:
            self._active_day = day
            self.deep_calls_today = 0
            self.deep_tokens_today = 0
        return day

    def can_spend_deep(self, estimated_tokens: int = 500, *, now: Optional[datetime] = None) -> bool:
        self._sync_day(now)
        if self.deep_calls_today >= self.daily_deep_call_limit:
            return False
        if self.deep_tokens_today + estimated_tokens > self.daily_deep_token_limit:
            return False
        return True

    def record_deep_spend(self, tokens: int, *, now: Optional[datetime] = None) -> None:
        self._sync_day(now)
        self.deep_calls_today += 1
        self.deep_tokens_today += max(0, tokens)

    def remaining_quota(self, *, now: Optional[datetime] = None) -> tuple[int, int]:
        self._sync_day(now)
        rem_calls = max(0, self.daily_deep_call_limit - self.deep_calls_today)
        rem_toks = max(0, self.daily_deep_token_limit - self.deep_tokens_today)
        return rem_calls, rem_toks


class ModelRouter:
    """Provider-neutral complexity & resilience dispatcher for Kiku."""

    def __init__(
        self,
        *,
        fast_provider: "LLMProvider",
        deep_provider: Optional["LLMProvider"] = None,
        local_fallback_provider: Optional["LLMProvider"] = None,
        budget: Optional[DailyBudgetBreaker] = None,
    ) -> None:
        self.fast_provider = fast_provider
        self.deep_provider = deep_provider
        self.local_fallback_provider = local_fallback_provider
        self.budget = budget or DailyBudgetBreaker()

    def _build_compact_deep_context(self, context: AssembledContext) -> AssembledContext:
        """Isolated sub-call digest: keeps ALL memory/status/safety lines, trims only old chat thread turns."""
        marker = "Активная нить диалога (межканальная):"
        if marker not in context.dynamic_tail:
            return context
        before, after = context.dynamic_tail.split(marker, 1)
        mem_anchor = "\nСтатус памяти:"
        if mem_anchor in after:
            thread_section, mem_rest = after.split(mem_anchor, 1)
            memory_tail = mem_anchor + mem_rest
        else:
            thread_section, memory_tail = after, ""
        thread_lines = [ln for ln in thread_section.splitlines() if ln.strip().startswith("- [")]
        kept_thread = thread_lines[-2:]
        rebuilt_tail = before.rstrip()
        if kept_thread:
            rebuilt_tail += f"\n{marker}\n" + "\n".join(kept_thread)
        rebuilt_tail += memory_tail
        return AssembledContext(
            profile_name=context.profile_name,
            static_system=context.static_system,
            dynamic_tail=rebuilt_tail,
            user_message=context.user_message,
            retrieval=context.retrieval,
        )

    def select_tier(
        self,
        context: AssembledContext,
        *,
        presence_mode: PresenceMode,
        force_deep: bool = False,
        now: Optional[datetime] = None,
    ) -> tuple[ModelTier, str, bool]:
        if self.deep_provider is None:
            return ModelTier.FAST, "single_fast_slot", False

        wants_deep = False
        reason = "routine_duty"
        if force_deep:
            wants_deep = True
            reason = "explicit_owner_force_deep"
        elif presence_mode == PresenceMode.SPARRING:
            wants_deep = True
            reason = "sparring_mode"
        elif context.retrieval.status == RetrievalStatus.CONFLICT_OR_SUPERSEDED:
            wants_deep = True
            reason = "memory_conflict_resolution"
        elif _DEEP_TRIGGER_RE.search(context.user_message):
            wants_deep = True
            reason = "complex_query_trigger"

        if not wants_deep:
            return ModelTier.FAST, reason, False

        est = _estimate_tokens(context)
        if not force_deep and not self.budget.can_spend_deep(est, now=now):
            return ModelTier.FAST, "daily_deep_budget_capped", True

        return ModelTier.DEEP, reason, False

    def dispatch(
        self,
        context: AssembledContext,
        *,
        presence_mode: PresenceMode = PresenceMode.DUTY,
        force_deep: bool = False,
        now: Optional[datetime] = None,
    ) -> tuple[str, list[DraftFact], RoutingDecision]:
        tier, reason, budget_capped = self.select_tier(
            context, presence_mode=presence_mode, force_deep=force_deep, now=now
        )

        try:
            if tier == ModelTier.DEEP and self.deep_provider is not None:
                deep_ctx = self._build_compact_deep_context(context)
                reply, drafts = self.deep_provider.generate(deep_ctx)
                tok = _estimate_tokens(deep_ctx, reply)
                self.budget.record_deep_spend(tok, now=now)
                rem_c, rem_t = self.budget.remaining_quota(now=now)
                return (
                    reply,
                    drafts,
                    RoutingDecision(
                        tier=ModelTier.DEEP,
                        reason=reason,
                        budget_capped=False,
                        degraded_offline=False,
                        estimated_tokens=tok,
                        remaining_deep_calls=rem_c,
                        remaining_deep_tokens=rem_t,
                    ),
                )

            reply, drafts = self.fast_provider.generate(context)
            tok = _estimate_tokens(context, reply)
            rem_c, rem_t = self.budget.remaining_quota(now=now)
            return (
                reply,
                drafts,
                RoutingDecision(
                    tier=ModelTier.FAST,
                    reason=reason,
                    budget_capped=budget_capped,
                    degraded_offline=False,
                    estimated_tokens=tok,
                    remaining_deep_calls=rem_c,
                    remaining_deep_tokens=rem_t,
                ),
            )
        except Exception as exc:
            if self.local_fallback_provider is None:
                raise
            reply, drafts = self.local_fallback_provider.generate(context)
            tok = _estimate_tokens(context, reply)
            rem_c, rem_t = self.budget.remaining_quota(now=now)
            return (
                reply,
                drafts,
                RoutingDecision(
                    tier=ModelTier.LOCAL_FALLBACK,
                    reason=f"cloud_error_fallback:{type(exc).__name__}",
                    budget_capped=budget_capped,
                    degraded_offline=True,
                    estimated_tokens=tok,
                    remaining_deep_calls=rem_c,
                    remaining_deep_tokens=rem_t,
                ),
            )
