from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pytest

from kiku_core import (
    ControlPlane,
    DailyBudgetBreaker,
    KikuDialogEngine,
    KikuStorageLayout,
    MemoryStore,
    MockLLMProvider,
    ModelRouter,
    ModelTier,
    NightSleepEngine,
    ProjectReadOnlyIngestor,
    TaskStatus,
    VasyaOrchestrator,
    default_kiku_ontology,
)
from kiku_core.models import (
    AssembledContext,
    Audience,
    DraftFact,
    FactOrigin,
    MemoryPermission,
    MemoryShelf,
    MemoryType,
    PresenceMode,
    RetrievalStatus,
    SpeakerRole,
)


class _StubProvider:
    def __init__(self, reply_text: str, *, fail: bool = False) -> None:
        self.reply_text = reply_text
        self.fail = fail
        self.calls: int = 0
        self.last_context: Optional[AssembledContext] = None

    def generate(self, context: AssembledContext) -> tuple[str, list[DraftFact]]:
        self.calls += 1
        self.last_context = context
        if self.fail:
            raise TimeoutError("Simulated cloud network outage")
        return self.reply_text, []


def test_seam1_and_seam2_cross_channel_hot_thread_isolation_and_flush(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "kiku.db")
    store.add_inner_circle_person(
        name="Алексей",
        relation="брат",
        consent_noted=True,
        shared_notes="Обсуждаем рыбалку и мастерскую",
    )
    ep_secret = store.add_episode("Кодовая фраза сейфа: северный ветер", speaker="owner", visibility=Audience.OWNER)
    store.add_fact(
        episode_id=ep_secret,
        subject="кодовая фраза сейфа",
        claim_summary="Кодовая фраза сейфа: северный ветер",
        verbatim_span="Кодовая фраза сейфа: северный ветер",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )

    cp = ControlPlane()
    long_reply = (
        "Главный вывод простой. Питание оставляем на пяти вольтах. "
        "Понижайка Mini560 держит ток с запасом.\n"
        "```python\nvoltage = 5.0\nmax_current = 4.0\n```\n"
        "- Пункт 1\n- Пункт 2\n- Пункт 3\n- Пункт 4"
    )
    prov = _StubProvider(long_reply)
    engine = KikuDialogEngine(store=store, control=cp, provider=prov)

    t0 = datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc)
    r1 = engine.handle_turn("Обсудим питание шеи", channel="desk_voice", now=t0)
    assert "```" not in r1.spoken_reply
    assert r1.visual_card is not None
    assert "```python" in r1.visual_card

    # 5 minutes later in Telegram: hot thread carries desk_voice context seamlessly!
    r2 = engine.handle_turn("И второй пункт туда же добавь", channel="telegram", now=t0 + timedelta(minutes=5))
    assert r2.context is not None
    assert "Активная нить диалога" in r2.context.dynamic_tail
    assert "[desk_voice] Вл: Обсудим питание шеи" in r2.context.dynamic_tail

    # Switch to INNER_CIRCLE: owner's hot thread MUST NOT leak, and speaker label uses person's name (not 'Вл')
    cp.audience = Audience.INNER_CIRCLE
    ri1 = engine.handle_turn(
        "Привет, как катушка?",
        speaker_role=SpeakerRole.INNER_CIRCLE,
        speaker_name="Алексей",
        channel="desk_voice",
        now=t0 + timedelta(minutes=6),
    )
    assert ri1.context is not None
    assert "Обсудим питание шеи" not in ri1.context.dynamic_tail
    ri2 = engine.handle_turn(
        "Продолжим про леску",
        speaker_role=SpeakerRole.INNER_CIRCLE,
        speaker_name="Алексей",
        channel="desk_voice",
        now=t0 + timedelta(minutes=7),
    )
    assert ri2.context is not None
    assert "[desk_voice] Алексей: Привет, как катушка?" in ri2.context.dynamic_tail
    assert "Вл: Привет, как катушка?" not in ri2.context.dynamic_tail
    cp.audience = Audience.OWNER

    # Switch to GUEST: hot thread of owner MUST NEVER leak to guests!
    engine.handle_turn("Кику, у нас гости", speaker_role=SpeakerRole.OWNER)
    rg = engine.handle_turn("О чём вы только что говорили?", speaker_role=SpeakerRole.GUEST, channel="desk_voice")
    assert rg.context is not None
    assert "Активная нить диалога" not in rg.context.dynamic_tail
    assert "питание шеи" not in rg.context.dynamic_tail
    engine.handle_turn("Гости ушли", speaker_role=SpeakerRole.OWNER)

    # QUARANTINE_FACT ('Кику, забудь ...') MUST immediately flush ActiveConversationThread (ADR-0032 §4)!
    q_turn = engine.handle_turn("Кику, забудь кодовая фраза сейфа", speaker_role=SpeakerRole.OWNER)
    assert q_turn.quarantine_result is not None and q_turn.quarantine_result.quarantined_fact_id is not None
    r_after_q = engine.handle_turn("Проверяем чистую нить", channel="mac_chat", now=t0 + timedelta(minutes=8))
    assert r_after_q.context is not None
    assert "Обсудим питание шеи" not in r_after_q.context.dynamic_tail

    # Switching to PresenceMode.OFF also flushes ActiveConversationThread and blocks format_recent
    engine.handle_turn("Кику, выключись", speaker_role=SpeakerRole.OWNER)
    assert engine.active_thread.format_recent(audience=Audience.OWNER, presence_mode=PresenceMode.OFF) == ""
    engine.handle_turn("Кику, дежурный режим", speaker_role=SpeakerRole.OWNER)
    r_after_off = engine.handle_turn("Снова на связи", channel="desk_voice", now=t0 + timedelta(minutes=9))
    assert r_after_off.context is not None
    assert "Проверяем чистую нить" not in r_after_off.context.dynamic_tail

    # After 30 minutes cooldown (>20m TTL), thread expires cleanly
    r3 = engine.handle_turn("Новая тема вечером", channel="mac_chat", now=t0 + timedelta(minutes=45))
    assert r3.context is not None
    assert "Снова на связи" not in r3.context.dynamic_tail
    store.close()


def test_seam3_and_seam7_router_deep_context_integrity_budget_and_xray(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "kiku.db")
    cp = ControlPlane()

    # Seed conflicting + untrusted facts to prove DEEP sub-call NEVER truncates memory/safety tail
    ep = store.add_episode("Разбор схемы развязки питания", speaker="owner", visibility=Audience.OWNER)
    store.add_fact(
        episode_id=ep,
        subject="схема развязки питания",
        claim_summary="Вариант А: диод Шоттки",
        verbatim_span="Ставим диод Шоттки",
        assistant_caveat="На диоде упадёт 0.3 В",
        origin=FactOrigin.DISPUTE_PAIR,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    store.add_fact(
        episode_id=ep,
        subject="схема развязки питания",
        claim_summary="Форум советует перемычку напрямую",
        verbatim_span="Совет с форума про перемычку",
        origin=FactOrigin.EXTERNAL_UNTRUSTED,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )

    fast = _StubProvider("Быстрый ответ дежурной модели.")
    deep = _StubProvider("Глубокий архитектурный разбор старшей модели.")
    local = _StubProvider("Локальный аварийный ответ с домашнего сервера.")
    budget = DailyBudgetBreaker(daily_deep_call_limit=1, daily_deep_token_limit=50_000)
    router = ModelRouter(fast_provider=fast, deep_provider=deep, local_fallback_provider=local, budget=budget)
    engine = KikuDialogEngine(store=store, control=cp, router=router)

    dt = datetime(2026, 12, 6, 21, 0, tzinfo=timezone.utc)

    # 1. Fill ActiveConversationThread with 4 routine FAST turns
    for idx in range(4):
        t_fast = engine.handle_turn(f"Короткая реплика номер {idx}", now=dt + timedelta(minutes=idx))
        assert t_fast.trace is not None
        assert t_fast.trace.selected_tier == ModelTier.FAST.value

    assert fast.calls == 4 and deep.calls == 0

    # 2. Complex architectural query with memory conflict + untrusted fact -> DEEP tier
    t_deep = engine.handle_turn(
        "Сравни схемы развязки питания",
        now=dt + timedelta(minutes=5),
    )
    assert t_deep.trace is not None
    assert t_deep.trace.selected_tier == ModelTier.DEEP.value
    assert deep.calls == 1
    assert deep.last_context is not None
    # Verify _build_compact_deep_context preserved ALL memory/safety sections while trimming old chat turns to 2!
    assert "Статус памяти: conflict_or_superseded" in deep.last_context.dynamic_tail
    assert "Опорные записи (макс. 5):" in deep.last_context.dynamic_tail
    assert "диод Шоттки" in deep.last_context.dynamic_tail
    assert "ВНЕШНИЙ НЕДОВЕРЕННЫЙ ИСТОЧНИК" in deep.last_context.dynamic_tail
    assert "Короткая реплика номер 0" not in deep.last_context.dynamic_tail
    assert "Короткая реплика номер 2" in deep.last_context.dynamic_tail
    assert "Короткая реплика номер 3" in deep.last_context.dynamic_tail

    # 3. Second complex query on same logical day -> budget breaker caps to FAST!
    t_capped = engine.handle_turn("Спроектируй новую плату развязки", now=dt + timedelta(minutes=6))
    assert t_capped.trace is not None
    assert t_capped.trace.selected_tier == ModelTier.FAST.value
    assert t_capped.trace.budget_capped is True
    assert deep.calls == 1

    # 4. Seam 7 X-ray ("Кику, почему ты так ответил?") -> 0 LLM calls, exact telemetry including deep quota!
    fast_before = fast.calls
    xray = engine.handle_turn("Кику, почему ты так ответил?", speaker_role=SpeakerRole.OWNER)
    assert fast.calls == fast_before
    assert "сработал дневной лимит бюджета" in xray.reply
    assert "остаток квоты deep=0 выз./" in xray.reply

    # Guest is denied X-ray access
    engine.handle_turn("Кику, у нас гости", speaker_role=SpeakerRole.OWNER)
    denied = engine.handle_turn("Кику, почему ты так ответил?", speaker_role=SpeakerRole.GUEST)
    assert "только владельцу" in denied.reply
    engine.handle_turn("Гости ушли", speaker_role=SpeakerRole.OWNER)

    # 5. Cloud outage -> automatic seamless fallback to local server model (not a brick!)
    fast.fail = True
    t_offline = engine.handle_turn("Какой статус датчиков?", now=dt + timedelta(minutes=7))
    assert t_offline.trace is not None
    assert t_offline.trace.selected_tier == ModelTier.LOCAL_FALLBACK.value
    assert t_offline.trace.degraded_offline is True
    assert "Локальный аварийный ответ" in t_offline.reply
    store.close()


def test_seam4_vasya_orchestrator_immutability_gates_and_two_phase_confirmation() -> None:
    orch = VasyaOrchestrator()

    # Guests, guest audience, and OFF mode cannot draft tasks
    with pytest.raises(PermissionError):
        orch.draft_task(goal="Сломать ветку", project_id="kiku", actor=SpeakerRole.GUEST)
    with pytest.raises(PermissionError):
        orch.draft_task(goal="В гостях", project_id="kiku", actor=SpeakerRole.OWNER, audience=Audience.GUEST)
    with pytest.raises(PermissionError):
        orch.draft_task(goal="В режиме выкл", project_id="kiku", actor=SpeakerRole.OWNER, presence_mode=PresenceMode.OFF)

    # Reversible branch task: immutable passport + blocks unconfirmed worker events
    t_rev = orch.draft_task(goal="Собрать тесты памяти", project_id="diy/kiku", reversible=True)
    with pytest.raises(FrozenInstanceError):
        t_rev.status = TaskStatus.RUNNING  # type: ignore[misc]

    with pytest.raises(PermissionError):
        orch.record_worker_event(t_rev.task_id, new_status=TaskStatus.DONE, summary="Подмена без подтверждения")

    with pytest.raises(PermissionError):
        orch.confirm_and_launch(t_rev.task_id, actor=SpeakerRole.OWNER, oral_confirmed=False)

    launched = orch.confirm_and_launch(t_rev.task_id, actor=SpeakerRole.OWNER, oral_confirmed=True)
    assert launched.status == TaskStatus.RUNNING
    assert launched.owner_confirmed is True

    # Routine progress tick returns None (silent visor badge, zero voice spam!)
    assert orch.record_worker_event(t_rev.task_id, new_status=TaskStatus.RUNNING, summary="Шаг 1/3") is None
    assert len(orch.active_visor_badges()) == 1
    # Decision fork & completion DO notify owner
    msg_dec = orch.record_worker_event(t_rev.task_id, new_status=TaskStatus.NEEDS_DECISION, summary="Выбрать порт")
    assert msg_dec is not None and "ждёт решения" in msg_dec
    msg_done = orch.record_worker_event(t_rev.task_id, new_status=TaskStatus.DONE, summary="38 тестов зелёные")
    assert msg_done is not None and "завершил" in msg_done

    # Irreversible production deploy: oral confirmation alone MUST be rejected!
    t_irrev = orch.draft_task(goal="Выкатить сайт наружу", project_id="mind-mesh-site", reversible=False)
    with pytest.raises(PermissionError, match="касание/кнопка"):
        orch.confirm_and_launch(t_irrev.task_id, actor=SpeakerRole.OWNER, oral_confirmed=True)
    irrev_launched = orch.confirm_and_launch(t_irrev.task_id, actor=SpeakerRole.OWNER, physical_touch_or_button=True)
    assert irrev_launched.status == TaskStatus.RUNNING
    assert irrev_launched.physical_touch_confirmed is True


def test_seam5_and_seam6_end_to_end_project_ingestor_and_night_sleep_engine(tmp_path: Path) -> None:
    # External secret file to verify symlink rejection
    secret_outside = tmp_path / "outside_secret.md"
    secret_outside.write_text("# Secret\n- секретный ключ (значение): нельзя читать\n", encoding="utf-8")

    # Create a mock owner project repository with structured slots and 12 ADRs (>10!)
    proj_dir = tmp_path / "mock_project"
    (proj_dir / "decisions").mkdir(parents=True)
    (proj_dir / "project.yaml").write_text("id: kiku\nname: Kiku\n", encoding="utf-8")
    (proj_dir / "state.md").write_text(
        "# State\nТекущая сборка головы.\n- визор Кику (форма): гнутый\n",
        encoding="utf-8",
    )
    for i in range(1, 13):
        (proj_dir / "decisions" / f"ADR-{i:04d}-rule.md").write_text(
            f"# ADR-{i:04d}\nИнженерное правило номер {i}.\n",
            encoding="utf-8",
        )
    # Malicious/accidental symlink inside decisions/ pointing outside project_dir
    (proj_dir / "decisions" / "ADR-9999-escape.md").symlink_to(secret_outside)

    layout = KikuStorageLayout(tmp_path / "kiku_server")
    layout.ensure_dirs()
    (layout.canon_dir / "persona.md").write_text("# Канон характера Кику\nСпокойный напарник.\n", encoding="utf-8")

    ont = default_kiku_ontology()
    store = MemoryStore(layout.index_db_path, storage=layout, ontology=ont)

    # Seam 5: Cold-start read-only ingestion (project.yaml + state.md + all 12 ADRs = 14 files; symlink rejected!)
    ingestor = ProjectReadOnlyIngestor(store)
    added_first = ingestor.sync_project_dir(proj_dir, project_id="kiku")
    assert added_first == 14
    assert store.retrieve_for_dialog("секретный ключ", audience=Audience.OWNER).status == RetrievalStatus.ABSTAIN
    # Second run on unchanged files does ZERO work (SHA-256 skip)
    assert ingestor.sync_project_dir(proj_dir, project_id="kiku") == 0

    now = datetime(2026, 12, 7, 3, 0, tzinfo=timezone.utc)
    old_dt = now - timedelta(days=45)

    # Old routine fact (45 days old) vs old ANCHOR constraint (45 days old)
    ep_old = store.add_episode("Забрать коробку в четверг", speaker="owner", visibility=Audience.OWNER, occurred_at=old_dt)
    store.add_fact(
        episode_id=ep_old,
        subject="коробка с почты",
        claim_summary="Забрать коробку в четверг",
        verbatim_span="Забрать коробку в четверг",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
        valid_from=old_dt,
    )
    store.add_fact(
        episode_id=ep_old,
        subject="шина серв",
        claim_summary="Шину серв выше 6 В не поднимать",
        verbatim_span="Шину серв выше 6 В не поднимать",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.PROJECT_CONSTRAINT,
        shelf=MemoryShelf.ANCHOR,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
        valid_from=old_dt,
    )

    # Fresh oral decision contradicting `state.md` canon slot (`визор Кику (форма): гнутый`) WITHOUT overwriting canon!
    ep_fresh = store.add_episode("Решили делать визор плоским", speaker="owner", visibility=Audience.OWNER, occurred_at=now)
    store.add_fact(
        episode_id=ep_fresh,
        subject="визор Кику",
        attribute="форма",
        attribute_value="плоский",
        claim_summary="Устно решили делать визор плоским",
        verbatim_span="Решили делать визор плоским",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
        valid_from=now,
    )

    # Seam 6: Run NightSleepEngine ("Пока я спал, пересобрал") — end-to-end conflict with ingested state.md!
    sleep = NightSleepEngine(store, layout)
    report = sleep.run_sleep_cycle(now=now, archive_after_days=30)

    assert report.verified_journal_entries == 2
    assert report.archived_routine_facts == 1
    assert report.detected_conflicts == 1
    assert report.backup_path is not None and report.backup_path.exists()
    conflict_files = list(layout.conflicts_dir.glob("*_conflicts.md"))
    assert conflict_files
    assert "гнутый" in conflict_files[0].read_text(encoding="utf-8")
    assert "плоский" in conflict_files[0].read_text(encoding="utf-8")
    assert "Пока я спал, пересобрал" in report.format_morning_note()

    # When owner updates state.md on disk to match oral decision, re-ingestion supersedes stale canon fact!
    (proj_dir / "state.md").write_text(
        "# State\nОбновлённая сборка головы.\n- визор Кику (форма): плоский\n",
        encoding="utf-8",
    )
    assert ingestor.sync_project_dir(proj_dir, project_id="kiku") == 1
    assert store.detect_oral_vs_canon_conflicts() == []

    # Old routine fact moved out of hot fast retrieval, but ANCHOR constraint remains active!
    assert store.retrieve_for_dialog("коробка с почты", audience=Audience.OWNER).status == RetrievalStatus.ABSTAIN
    assert store.retrieve_for_dialog("коробка с почты", audience=Audience.OWNER, include_history=True).status == RetrievalStatus.EXACT_MATCH
    assert store.retrieve_for_dialog("шина серв", audience=Audience.OWNER).status == RetrievalStatus.EXACT_MATCH

    eng = KikuDialogEngine(store=store, control=ControlPlane(), provider=MockLLMProvider())
    assert eng.handle_turn("Что по шине серв?").reply != ""
    store.close()
