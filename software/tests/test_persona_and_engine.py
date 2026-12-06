from kiku_core.control import ControlPlane
from kiku_core.engine import KikuDialogEngine, MockLLMProvider
from kiku_core.memory import MemoryStore
from kiku_core.models import (
    Audience,
    FactOrigin,
    MemoryPermission,
    MemoryShelf,
    MemoryType,
    PresenceMode,
    SpeakerRole,
)
from kiku_core.persona import ContextAssembler


def test_persona_reinjected_every_call_and_switches_profile(tmp_path):
    store = MemoryStore(tmp_path / "kiku.db")
    cp = ControlPlane()
    assembler = ContextAssembler()

    # Work profile: static prefix stays compact (<300 words/approx tokens) & includes core rules
    ctx_work = assembler.build(
        user_message="Что с проектом?",
        control=cp,
        retrieval=store.retrieve_for_dialog("Что с проектом?", Audience.OWNER),
    )
    assert "Кику" in ctx_work.static_system
    assert "подхалим" in ctx_work.static_system.lower() or "лест" in ctx_work.static_system.lower()
    assert len(ctx_work.static_system.split()) < 220

    # Stress/alert lowers irony to 0%
    ctx_alert = assembler.build(
        user_message="Всё упало, горит!",
        control=cp,
        retrieval=store.retrieve_for_dialog("Всё упало", Audience.OWNER),
        stress_signal=True,
    )
    assert "0%" in ctx_alert.dynamic_tail

    # Guest mode swaps to sharp companion profile
    cp.set_audience(Audience.GUEST, actor=SpeakerRole.OWNER)
    ctx_guest = assembler.build(
        user_message="Зачем ты вообще нужен?",
        control=cp,
        retrieval=store.retrieve_for_dialog("Зачем ты нужен", Audience.GUEST),
    )
    assert ctx_guest.profile_name == "guest_sharp"
    assert ctx_guest.static_system != ctx_work.static_system


def test_engine_enforces_can_write_and_triple_permission(tmp_path):
    store = MemoryStore(tmp_path / "kiku.db")
    cp = ControlPlane()
    engine = KikuDialogEngine(store=store, control=cp, provider=MockLLMProvider())

    # Add an implicit-only memory (use implicitly, do NOT announce aloud)
    ep = store.add_episode("Вчера сильно устал на монтаже.", "owner", Audience.OWNER)
    store.add_fact(
        episode_id=ep,
        subject="усталость монтаж",
        claim_summary="Владелец устал на монтаже",
        verbatim_span="Вчера сильно устал на монтаже.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.USE_IMPLICITLY,
        visibility=Audience.OWNER,
    )
    # Add a retain-only memory (must NOT be injected into dialog prompt)
    store.add_fact(
        episode_id=ep,
        subject="усталость монтаж",
        claim_summary="Личная заметка только для архива",
        verbatim_span="Только для архива.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.RETAIN_ONLY,
        visibility=Audience.OWNER,
    )

    turn = engine.handle_turn("Как дела с монтажом и усталостью?", speaker_role=SpeakerRole.OWNER)
    assert "USE_IMPLICITLY" in turn.context.dynamic_tail
    assert "Только для архива" not in turn.context.dynamic_tail

    # In GUEST mode, engine must write ZERO episodes/facts even if LLM suggests a draft fact
    cp.set_audience(Audience.GUEST, actor=SpeakerRole.OWNER)
    ep_count_before = store.count_episodes()
    fact_count_before = store.count_facts()
    turn_guest = engine.handle_turn("Запомни, что я люблю кофе!", speaker_role=SpeakerRole.GUEST)
    assert store.count_episodes() == ep_count_before
    assert store.count_facts() == fact_count_before
    assert turn_guest.context.profile_name == "guest_sharp"

    # In OFF mode, engine stays silent and writes zero (including forget / repair_miss)
    cp.set_presence_mode(PresenceMode.OFF, actor=SpeakerRole.OWNER)
    turn_off = engine.handle_turn("Привет, Кику", speaker_role=SpeakerRole.OWNER)
    assert turn_off.reply == ""
    assert store.count_episodes() == ep_count_before

    turn_off_forget = engine.handle_turn("Кику, забудь про усталость", speaker_role=SpeakerRole.OWNER)
    assert turn_off_forget.reply == ""
    assert turn_off_forget.quarantine_result is None
    assert store.count_failure_events() == 0


def test_engine_no_record_e2e_and_inner_circle_origin_and_failure_gate(tmp_path):
    with MemoryStore(tmp_path / "kiku.db") as store:
        cp = ControlPlane()
        engine = KikuDialogEngine(store=store, control=cp, provider=MockLLMProvider())

        # NO_RECORD suppresses next turn write, then resets
        t_nr = engine.handle_turn("не пиши это", speaker_role=SpeakerRole.OWNER)
        assert "без записи" in t_nr.reply.lower()
        ep_before = store.count_episodes()
        engine.handle_turn("Секретная разовая мысль", speaker_role=SpeakerRole.OWNER)
        assert store.count_episodes() == ep_before
        engine.handle_turn("Обычная следующая фраза", speaker_role=SpeakerRole.OWNER)
        assert store.count_episodes() == ep_before + 1

        # INNER_CIRCLE write gets OBSERVATION origin (never OWNER_DIRECT) & cannot log failure_events
        cp.set_audience(Audience.INNER_CIRCLE, actor=SpeakerRole.OWNER)
        engine.handle_turn("мимо", speaker_role=SpeakerRole.INNER_CIRCLE)
        assert store.count_failure_events() == 0

        engine.handle_turn("Привет, я Кирилл", speaker_role=SpeakerRole.INNER_CIRCLE, speaker_name="Кирилл")
        ic_facts = store.retrieve_for_dialog("попытка записи", audience=Audience.INNER_CIRCLE)
        assert len(ic_facts.items) == 1
        assert ic_facts.items[0].origin == FactOrigin.OBSERVATION
        assert ic_facts.items[0].visibility == Audience.INNER_CIRCLE


def test_engine_proactive_gate_and_error_cleanup(tmp_path):
    class FailingProvider:
        def generate(self, context):
            raise RuntimeError("boom")

    with MemoryStore(tmp_path / "kiku.db") as store:
        cp = ControlPlane()
        engine = KikuDialogEngine(store=store, control=cp, provider=MockLLMProvider())

        # Reactive default -> proactive blocked
        assert engine.handle_proactive_event("server_alert", "Диск 95%") is None

        # Enable proactive -> allowed event fires, disallowed discipline event blocked
        cp.process_input("Кику, проактивный режим", speaker_role=SpeakerRole.OWNER)
        assert engine.handle_proactive_event("discipline_nag", "Сидишь 4 часа") is None
        alert_reply = engine.handle_proactive_event("server_alert", "Сервис упал")
        assert alert_reply is not None

        # Provider error still cleans up operational state and write suppression
        bad_engine = KikuDialogEngine(store=store, control=cp, provider=FailingProvider())
        bad_engine.handle_turn("не пиши это", speaker_role=SpeakerRole.OWNER)
        try:
            bad_engine.handle_turn("Сломай провайдер", speaker_role=SpeakerRole.OWNER)
        except RuntimeError:
            pass
        assert cp.operational_state.value == "calm"
        assert cp.can_write(SpeakerRole.OWNER) is True


def test_openai_compat_provider_fails_closed_without_config(tmp_path, monkeypatch):
    import pytest
    from kiku_core.engine import OpenAICompatProvider

    monkeypatch.delenv("KIKU_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("KIKU_LLM_MODEL", raising=False)
    provider = OpenAICompatProvider()
    with MemoryStore(tmp_path / "kiku.db") as store:
        cp = ControlPlane()
        assembler = ContextAssembler()
        ctx = assembler.build(
            user_message="Привет",
            control=cp,
            retrieval=store.retrieve_for_dialog("Привет", Audience.OWNER),
        )
        with pytest.raises(RuntimeError):
            provider.generate(ctx)


def test_guest_mode_engine_blocks_owner_forget_and_failure_logging(tmp_path):
    with MemoryStore(tmp_path / "kiku.db") as store:
        ep = store.add_episode("Важный факт о корпусе.", "owner", Audience.OWNER)
        fid = store.add_fact(
            episode_id=ep,
            subject="корпус",
            claim_summary="Важный факт о корпусе",
            verbatim_span="Важный факт о корпусе.",
            origin=FactOrigin.OWNER_DIRECT,
            memory_type=MemoryType.FACT,
            shelf=MemoryShelf.ACTIVE,
            permission=MemoryPermission.MENTION_EXPLICITLY,
            visibility=Audience.OWNER,
        )
        cp = ControlPlane()
        cp.set_audience(Audience.GUEST, actor=SpeakerRole.OWNER)
        engine = KikuDialogEngine(store=store, control=cp, provider=MockLLMProvider())

        res_forget = engine.handle_turn("Кику, забудь про корпус", speaker_role=SpeakerRole.OWNER)
        assert res_forget.quarantine_result is None
        assert store.retrieve_for_dialog("корпус", Audience.OWNER).items[0].fact_id == fid

        engine.handle_turn("мимо", speaker_role=SpeakerRole.GUEST)
        assert store.count_failure_events() == 0
