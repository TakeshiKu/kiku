from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from typing import Optional, Protocol

from .body import BodyManifest
from .control import ControlPlane
from .memory import MemoryStore
from .models import (
    AssembledContext,
    Audience,
    DraftFact,
    FactOrigin,
    InterceptAction,
    MemoryShelf,
    OperationalState,
    PresenceMode,
    RetrievalResult,
    RetrievalStatus,
    SearchDepth,
    SpeakerRole,
    TurnResult,
)
from .persona import ContextAssembler

ALLOWED_PROACTIVE_EVENTS = frozenset({"server_alert", "agent_waiting", "owner_timer"})


class LLMProvider(Protocol):
    """Provider-neutral model interface (no lock-in to any vendor)."""

    def generate(self, context: AssembledContext) -> tuple[str, list[DraftFact]]:
        ...


class MockLLMProvider:
    """Deterministic stub for unit tests (never presented as proof of live LLM quality)."""

    def generate(self, context: AssembledContext) -> tuple[str, list[DraftFact]]:
        ret = context.retrieval
        if context.profile_name == "guest_sharp":
            return (
                "Личный отдел на замке, но поболтать можно.",
                [
                    # Deliberately proposes a draft fact to verify code enforces write/origin gates
                    DraftFact(
                        subject="попытка записи из гостевого",
                        claim_summary="Тестовый черновик от модели",
                        verbatim_span=context.user_message,
                    )
                ],
            )
        if ret.status == RetrievalStatus.ABSTAIN:
            return ("Не знаю, в памяти об этом данных нет. Можем проверить или записать.", [])
        if ret.status == RetrievalStatus.PARTIAL_ENTITY_MISS and ret.items:
            neighbor = ret.items[0]
            return (
                f"Точных данных по запросу нет, врать не буду. Есть только соседняя запись: {neighbor.claim_summary}.",
                [],
            )
        if ret.items:
            top = ret.items[0]
            if top.assistant_caveat:
                return (
                    f"Помню обе стороны: ты говорил «{top.verbatim_span}», я возражал «{top.assistant_caveat}».",
                    [],
                )
            return (f"{top.claim_summary}.", [])
        return ("Принято.", [])


class OpenAICompatProvider:
    """Thin stdlib HTTP adapter for any OpenAI-compatible endpoint (configured via env vars)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 20.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("KIKU_LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("KIKU_LLM_API_KEY", "")
        self.model = model or os.getenv("KIKU_LLM_MODEL", "")
        self.timeout_s = timeout_s

    def generate(self, context: AssembledContext) -> tuple[str, list[DraftFact]]:
        if not self.base_url or not self.model:
            raise RuntimeError("Set KIKU_LLM_BASE_URL and KIKU_LLM_MODEL to use live LLMProvider.")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": context.static_system},
                {"role": "system", "content": context.dynamic_tail},
                {"role": "user", "content": context.user_message},
            ],
            "temperature": 0.4,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        return text, []


class GeminiCLIProvider:
    """Provider adapter calling the sanctioned local `gemini-api` CLI (no direct credential handling)."""

    def __init__(
        self,
        model: str = "gemini-3.8-flash",
        timeout_s: float = 45.0,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s

    def generate(self, context: AssembledContext) -> tuple[str, list[DraftFact]]:
        system_prompt = f"{context.static_system}\n\n{context.dynamic_tail}"
        cmd = [
            "gemini-api",
            "generate",
            context.user_message,
            "-m",
            self.model,
            "--system",
            system_prompt,
            "--stream=false",
            "-o",
            "json",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"gemini-api failed (rc={proc.returncode}): {err}")
        data = json.loads(proc.stdout)
        chunks: list[str] = []
        for step in data.get("steps", []):
            if step.get("type") == "model_output":
                for part in step.get("content", []):
                    if isinstance(part, dict) and part.get("type") == "text":
                        chunks.append(part.get("text", ""))
        text = "".join(chunks).strip()
        return text, []


class KikuDialogEngine:
    """Single-step deterministic dialog pipeline wrapping ControlPlane -> MemoryStore -> ContextAssembler -> LLM."""

    def __init__(
        self,
        *,
        store: MemoryStore,
        control: ControlPlane,
        provider: LLMProvider,
        assembler: Optional[ContextAssembler] = None,
        body: Optional[BodyManifest] = None,
    ) -> None:
        if body is not None:
            body.validate()
        self.store = store
        self.control = control
        self.provider = provider
        self.assembler = assembler or ContextAssembler()
        self.body = body

    def attach_body(self, body: Optional[BodyManifest]) -> None:
        """Hot-swap the active physical shell without restarting or mutating core memory/persona."""
        if body is not None:
            body.validate()
        self.body = body

    def handle_proactive_event(self, event_type: str, summary: str) -> Optional[str]:
        """Code-gated proactive entry point: zero LLM calls unless toggle, mode, and whitelist allow."""
        if event_type not in ALLOWED_PROACTIVE_EVENTS:
            return None
        if not self.control.can_speak_proactively():
            return None
        try:
            self.control.set_operational_state(
                OperationalState.ALERT if event_type == "server_alert" else OperationalState.CALM
            )
            context = self.assembler.build(
                user_message=f"[Событие {event_type}] {summary}",
                control=self.control,
                retrieval=RetrievalResult(status=RetrievalStatus.EXACT_MATCH, items=[]),
                stress_signal=(event_type == "server_alert"),
                body=self.body,
            )
            reply, _ = self.provider.generate(context)
            return reply
        finally:
            self.control.set_operational_state(OperationalState.CALM)

    def handle_turn(
        self,
        user_message: str,
        *,
        speaker_role: SpeakerRole = SpeakerRole.OWNER,
        speaker_name: Optional[str] = None,
        evaluative_query: bool = False,
        include_history: bool = False,
        depth: SearchDepth = SearchDepth.FAST,
        stress_signal: bool = False,
        source_is_external_untrusted: bool = False,
    ) -> TurnResult:
        # 1. Pre-LLM deterministic ControlPlane intercept
        intercept = self.control.process_input(user_message, speaker_role=speaker_role)

        if intercept.action == InterceptAction.QUARANTINE_FACT:
            qres = self.store.quarantine_by_query(intercept.target_query or "")
            return TurnResult(reply=qres.message, intercept=intercept, quarantine_result=qres)

        if intercept.action == InterceptAction.REPAIR_MISS:
            if self.control.can_log_failure(speaker_role=speaker_role):
                self.store.log_failure_event("repair_miss", user_message)
            return TurnResult(reply=intercept.message, intercept=intercept)

        if intercept.action != InterceptAction.PASS_THROUGH:
            return TurnResult(reply=intercept.message, intercept=intercept)

        if self.control.presence_mode == PresenceMode.OFF:
            return TurnResult(reply="", intercept=intercept)

        try:
            # 2. Deterministic memory retrieval under strict visibility
            self.control.set_operational_state(OperationalState.SEARCHING)
            retrieval = self.store.retrieve_for_dialog(
                user_message,
                audience=self.control.audience,
                evaluative_query=evaluative_query,
                include_history=include_history,
                depth=depth,
            )

            active_person = None
            if self.control.audience == Audience.INNER_CIRCLE and speaker_name:
                active_person = self.store.get_inner_circle_person(
                    speaker_name, audience=self.control.audience
                )

            # 3. Cache-stable context assembly with forced persona re-injection
            context = self.assembler.build(
                user_message=user_message,
                control=self.control,
                retrieval=retrieval,
                stress_signal=stress_signal,
                active_person=active_person,
                body=self.body,
            )

            # 4. Single-step model generation
            reply, draft_facts = self.provider.generate(context)

            # 5. Code-enforced write gate (LLM can NEVER override can_write, origin, or visibility)
            wrote_episode_id: Optional[str] = None
            if self.control.can_write(speaker_role):
                vis = self.control.allowed_write_visibility(speaker_role)
                if vis is not None:
                    wrote_episode_id = self.store.add_episode(
                        verbatim_text=user_message,
                        speaker=speaker_name or speaker_role.value,
                        visibility=vis,
                    )
                    if source_is_external_untrusted:
                        enforced_origin = FactOrigin.EXTERNAL_UNTRUSTED
                    elif speaker_role == SpeakerRole.OWNER:
                        enforced_origin = FactOrigin.OWNER_DIRECT
                    else:
                        enforced_origin = FactOrigin.OBSERVATION
                    for df in draft_facts:
                        if df.subject.strip() and df.claim_summary.strip() and df.verbatim_span.strip():
                            self.store.add_fact(
                                episode_id=wrote_episode_id,
                                subject=df.subject.strip(),
                                claim_summary=df.claim_summary.strip(),
                                verbatim_span=df.verbatim_span.strip(),
                                origin=enforced_origin,
                                memory_type=df.memory_type,
                                shelf=MemoryShelf.ACTIVE,
                                permission=df.permission,
                                visibility=vis,
                                assistant_caveat=df.assistant_caveat,
                            )

            return TurnResult(
                reply=reply,
                intercept=intercept,
                context=context,
                wrote_episode_id=wrote_episode_id,
            )
        finally:
            self.control.consume_write_suppression()
            self.control.set_operational_state(OperationalState.CALM)
