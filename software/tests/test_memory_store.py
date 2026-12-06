from datetime import datetime, timezone

import pytest

from kiku_core.memory import MemoryStore
from kiku_core.models import (
    Audience,
    FactOrigin,
    MemoryPermission,
    MemoryShelf,
    MemoryType,
    RetrievalStatus,
    SearchDepth,
)
from kiku_core.morphology import compute_logical_day


def test_logical_day_boundary_at_05_00_sc27():
    # 02:30 on Dec 7 belongs to logical day Dec 6 (SC-27)
    dt_night = datetime(2026, 12, 7, 2, 30, tzinfo=timezone.utc)
    dt_morning = datetime(2026, 12, 7, 5, 1, tzinfo=timezone.utc)
    assert compute_logical_day(dt_night) == "2026-12-06"
    assert compute_logical_day(dt_morning) == "2026-12-07"


def test_decision_superseding_and_verbatim_span_sc05(tmp_path):
    store = MemoryStore(tmp_path / "kiku.db")
    ep1 = store.add_episode(
        verbatim_text="Вроде визор сделаем гнутым из шара, но пока не уверен.",
        speaker="owner",
        visibility=Audience.OWNER,
    )
    f1 = store.add_fact(
        episode_id=ep1,
        subject="визор",
        claim_summary="Предварительно гнутый визор из шара (сомнение)",
        verbatim_span="Вроде визор сделаем гнутым из шара, но пока не уверен.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    ep2 = store.add_episode(
        verbatim_text="Отбой по шару, переходим на плоский визор.",
        speaker="owner",
        visibility=Audience.OWNER,
    )
    f2 = store.add_fact(
        episode_id=ep2,
        subject="визор",
        claim_summary="Утверждён плоский визор",
        verbatim_span="Отбой по шару, переходим на плоский визор.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.PROJECT_CONSTRAINT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
        supersedes_fact_id=f1,
    )

    # Current question gets ONLY active decision with exact verbatim_span
    res = store.retrieve_for_dialog("Какой визор мы делаем?", audience=Audience.OWNER)
    assert res.status == RetrievalStatus.EXACT_MATCH
    assert len(res.items) == 1
    assert res.items[0].fact_id == f2
    assert "плоский визор" in res.items[0].verbatim_span

    # Historical question lifts superseded chain
    hist = store.retrieve_for_dialog(
        "Почему отказались от гнутого визора?",
        audience=Audience.OWNER,
        include_history=True,
        depth=SearchDepth.DEEP,
    )
    ids = {item.fact_id for item in hist.items}
    assert f1 in ids and f2 in ids


def test_partial_entity_miss_prevents_hallucination_sc20(tmp_path):
    store = MemoryStore(tmp_path / "kiku.db")
    ep = store.add_episode(
        verbatim_text="Обойма привода STS3215 села плотно с зазором 0,15 мм.",
        speaker="owner",
        visibility=Audience.OWNER,
    )
    store.add_fact(
        episode_id=ep,
        subject="обойма привода STS3215",
        claim_summary="Зазор посадки обоймы привода STS3215 равен 0,15 мм",
        verbatim_span="Обойма привода STS3215 села плотно с зазором 0,15 мм.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.PROJECT_CONSTRAINT,
        shelf=MemoryShelf.ANCHOR,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )

    # Ask about "верхняя крышка" (never measured) with shared attribute "зазор"
    res = store.retrieve_for_dialog("Какой зазор мы утвердили для верхней крышки?", audience=Audience.OWNER)
    assert res.status == RetrievalStatus.PARTIAL_ENTITY_MISS
    assert len(res.items) == 1
    assert res.items[0].partial_neighbor is True

    # Completely unknown topic -> ABSTAIN
    abstain = store.retrieve_for_dialog("Какая длина кабеля для кофемашины?", audience=Audience.OWNER)
    assert abstain.status == RetrievalStatus.ABSTAIN
    assert abstain.items == []


def test_dispute_pair_and_sycophancy_router_gate_sc25(tmp_path):
    store = MemoryStore(tmp_path / "kiku.db")
    ep = store.add_episode(
        verbatim_text="Давай крутить большую модель локально на слабом CPU. — Кику: для голоса будет тормозить.",
        speaker="owner",
        visibility=Audience.OWNER,
    )
    store.add_fact(
        episode_id=ep,
        subject="локальная модель CPU",
        claim_summary="Спор про запуск тяжёлой локальной модели на CPU",
        verbatim_span="Давай крутить большую модель локально на слабом CPU.",
        assistant_caveat="Для живого голоса на CPU без GPU будет тормозить; годится только как офлайн-резерв.",
        origin=FactOrigin.DISPUTE_PAIR,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    store.add_fact(
        episode_id=ep,
        subject="локальная модель CPU",
        claim_summary="Владелец любит полностью автономные решения",
        verbatim_span="Мне нравится идея полной автономности.",
        origin=FactOrigin.OBSERVATION,
        memory_type=MemoryType.PREFERENCE,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.USE_IMPLICITLY,
        visibility=Audience.OWNER,
    )

    # Evaluative/critical query hides PREFERENCE (SC-25) and keeps both sides of dispute (MIST)
    res = store.retrieve_for_dialog(
        "Поругай честно идею запуска локальной модели на CPU",
        audience=Audience.OWNER,
        evaluative_query=True,
    )
    assert all(item.memory_type != MemoryType.PREFERENCE for item in res.items)
    assert any(item.assistant_caveat for item in res.items)


def test_soft_quarantine_forgetting_restore_and_fail_closed_ambiguity(tmp_path):
    store = MemoryStore(tmp_path / "kiku.db")
    ep = store.add_episode("Идея про рекламу ролика и пост про рекламу в канале.", "owner", Audience.OWNER)
    f1 = store.add_fact(
        episode_id=ep,
        subject="реклама ролика",
        claim_summary="Идея рекламы январского ролика",
        verbatim_span="Идея про рекламу ролика.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    f2 = store.add_fact(
        episode_id=ep,
        subject="реклама поста",
        claim_summary="Идея рекламы поста в канале",
        verbatim_span="Пост про рекламу в канале.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )

    # Ambiguous text quarantine -> fail-closed returns both candidates, deletes nothing
    amb = store.quarantine_by_query("реклама")
    assert amb.quarantined_fact_id is None
    assert len(amb.ambiguous_candidates) == 2

    # Specific fact_id quarantine removes from search immediately (zero zombie recall)
    v_before = store.contour_version
    ok = store.quarantine_fact(f1)
    assert ok is True
    assert store.contour_version == v_before + 1

    res = store.retrieve_for_dialog("реклама ролика", audience=Audience.OWNER)
    assert all(item.fact_id != f1 for item in res.items)

    # Rebuild index must NOT resurrect quarantined fact
    store.rebuild_fts_index()
    res_after_rebuild = store.retrieve_for_dialog("реклама ролика", audience=Audience.OWNER)
    assert all(item.fact_id != f1 for item in res_after_rebuild.items)

    # Owner can restore quarantined fact safely!
    assert store.restore_fact(f1) is True
    res_restored = store.retrieve_for_dialog("реклама ролика", audience=Audience.OWNER)
    assert any(item.fact_id == f1 for item in res_restored.items)

    # Permanent delete requires explicit confirmation
    with pytest.raises(PermissionError):
        store.hard_delete_fact(f2, confirmed_by_owner=False)
    assert store.hard_delete_fact(f2, confirmed_by_owner=True) is True


def test_visibility_isolation_guest_and_inner_circle_sc18(tmp_path):
    store = MemoryStore(tmp_path / "kiku.db")
    ep_secret = store.add_episode("Бюджет сборки корпуса 22000 рублей.", "owner", Audience.OWNER)
    store.add_fact(
        episode_id=ep_secret,
        subject="бюджет сборки",
        claim_summary="План бюджета корпуса 22000 рублей",
        verbatim_span="Бюджет сборки корпуса 22000 рублей.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    store.add_inner_circle_person(
        name="Кирилл",
        relation="брат",
        consent_noted=True,
        shared_notes="Любит настольные игры и машины",
    )
    ep_ic = store.add_episode("С Кириллом шутили про настольную игру Каркассон.", "owner", Audience.INNER_CIRCLE)
    store.add_fact(
        episode_id=ep_ic,
        subject="Кирилл настольная игра",
        claim_summary="Кирилл любит Каркассон",
        verbatim_span="С Кириллом шутили про настольную игру Каркассон.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.INNER_CIRCLE,
    )

    # Guest sees ZERO owner facts and ZERO inner-circle facts
    guest_res = store.retrieve_for_dialog("бюджет сборки", audience=Audience.GUEST)
    assert guest_res.status == RetrievalStatus.ABSTAIN
    assert guest_res.items == []

    # Inner circle sees ZERO owner secrets, but sees inner-circle shelf + person profile
    ic_secret = store.retrieve_for_dialog("бюджет сборки", audience=Audience.INNER_CIRCLE)
    assert ic_secret.items == []
    ic_shared = store.retrieve_for_dialog("Кирилл настольная игра", audience=Audience.INNER_CIRCLE)
    assert len(ic_shared.items) == 1
    assert store.get_inner_circle_person("Кирилл") is not None


def test_typed_tool_barrier_blocks_preferences_keeps_constraints(tmp_path):
    store = MemoryStore(tmp_path / "kiku.db")
    ep = store.add_episode("Питание приводов строго 5 В. Я не люблю переплачивать.", "owner", Audience.OWNER)
    store.add_fact(
        episode_id=ep,
        subject="питание приводов",
        claim_summary="Питание сервоприводов строго 5 В, выше нельзя",
        verbatim_span="Питание приводов строго 5 В.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.PROJECT_CONSTRAINT,
        shelf=MemoryShelf.ANCHOR,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    store.add_fact(
        episode_id=ep,
        subject="питание приводов",
        claim_summary="Владелец бережливый и выбирает самый дешёвый вариант",
        verbatim_span="Я не люблю переплачивать.",
        origin=FactOrigin.OBSERVATION,
        memory_type=MemoryType.PREFERENCE,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.USE_IMPLICITLY,
        visibility=Audience.OWNER,
    )

    tool_items = store.retrieve_for_tool_call("питание приводов", audience=Audience.OWNER)
    assert len(tool_items) == 1
    assert tool_items[0].memory_type == MemoryType.PROJECT_CONSTRAINT
    assert all(i.memory_type in {MemoryType.PROJECT_CONSTRAINT, MemoryType.FACT} for i in tool_items)

    # Tool barrier MUST also respect audience visibility (GUEST sees 0 owner constraints)
    guest_tools = store.retrieve_for_tool_call("питание приводов", audience=Audience.GUEST)
    assert guest_tools == []


def test_partial_entity_miss_compound_noun_drive_cover_sc20(tmp_path):
    with MemoryStore(tmp_path / "kiku.db") as store:
        ep = store.add_episode("Обойма привода STS3215 села с зазором 0,15 мм.", "owner", Audience.OWNER)
        store.add_fact(
            episode_id=ep,
            subject="обойма привода STS3215",
            claim_summary="Зазор обоймы привода STS3215 равен 0,15 мм",
            verbatim_span="Обойма привода STS3215 села с зазором 0,15 мм.",
            origin=FactOrigin.OWNER_DIRECT,
            memory_type=MemoryType.PROJECT_CONSTRAINT,
            shelf=MemoryShelf.ANCHOR,
            permission=MemoryPermission.MENTION_EXPLICITLY,
            visibility=Audience.OWNER,
        )
        # Shares "привод" AND "зазор", but "крышка" is missing -> MUST be PARTIAL_ENTITY_MISS!
        res = store.retrieve_for_dialog("Какой зазор у верхней крышки привода?", audience=Audience.OWNER)
        assert res.status == RetrievalStatus.PARTIAL_ENTITY_MISS
        assert "крышка" in res.missing_subject_lemmas


def test_dual_truth_same_subject_conflict_sc13(tmp_path):
    with MemoryStore(tmp_path / "kiku.db") as store:
        ep = store.add_episode("В будни работаю с 9 утра, в выходные с 11.", "owner", Audience.OWNER)
        store.add_fact(
            episode_id=ep,
            subject="ритм работы",
            claim_summary="По будням старт работы в 09:00",
            verbatim_span="В будни работаю с 9 утра.",
            origin=FactOrigin.OWNER_DIRECT,
            memory_type=MemoryType.FACT,
            shelf=MemoryShelf.ACTIVE,
            permission=MemoryPermission.MENTION_EXPLICITLY,
            visibility=Audience.OWNER,
        )
        store.add_fact(
            episode_id=ep,
            subject="ритм работы",
            claim_summary="По выходным старт работы в 11:00",
            verbatim_span="В выходные с 11.",
            origin=FactOrigin.OWNER_DIRECT,
            memory_type=MemoryType.FACT,
            shelf=MemoryShelf.ACTIVE,
            permission=MemoryPermission.MENTION_EXPLICITLY,
            visibility=Audience.OWNER,
        )
        res = store.retrieve_for_dialog("Какой у меня ритм работы?", audience=Audience.OWNER)
        assert res.status == RetrievalStatus.CONFLICT_OR_SUPERSEDED
        assert len(res.items) == 2


def test_autobiography_and_inner_circle_person_visibility_sql(tmp_path):
    with MemoryStore(tmp_path / "kiku.db") as store:
        store.add_autobiography_entry(
            level="life_period",
            title="Сборка Кику Сезон 1",
            summary="Построение домашнего напарника с памятью и 4-осевой шеей",
            period_label="2026-11..2026-12",
            visibility=Audience.OWNER,
        )
        store.add_inner_circle_person(
            name="Кирилл",
            relation="брат",
            consent_noted=True,
            shared_notes="Настольные игры",
        )
        assert len(store.list_autobiography(Audience.OWNER)) == 1
        assert store.list_autobiography(Audience.GUEST) == []
        assert store.list_autobiography(Audience.INNER_CIRCLE) == []

        # Inner circle person hidden from random GUEST in SQL
        assert store.get_inner_circle_person("Кирилл", audience=Audience.GUEST) is None
        assert store.get_inner_circle_person("Кирилл", audience=Audience.INNER_CIRCLE) is not None
        assert store.get_inner_circle_person("Кирилл", audience=Audience.OWNER) is not None


def test_exact_code_retrieval_and_readable_diary_export(tmp_path):
    with MemoryStore(tmp_path / "kiku.db") as store:
        ep = store.add_episode("Приняли решение ADR-0032 по памяти и проверили STS3215.", "owner", Audience.OWNER)
        store.add_fact(
            episode_id=ep,
            subject="ADR-0032 STS3215",
            claim_summary="Документ ADR-0032 и привод STS3215 утверждены",
            verbatim_span="Приняли решение ADR-0032 по памяти и проверили STS3215.",
            origin=FactOrigin.OWNER_DIRECT,
            memory_type=MemoryType.PROJECT_CONSTRAINT,
            shelf=MemoryShelf.ANCHOR,
            permission=MemoryPermission.MENTION_EXPLICITLY,
            visibility=Audience.OWNER,
        )
        res = store.retrieve_for_dialog("Что в ADR-0032?", audience=Audience.OWNER)
        assert res.status == RetrievalStatus.EXACT_MATCH
        assert len(res.items) == 1
        assert len(store.export_readable_summary(Audience.OWNER)) == 1
        assert store.export_readable_summary(Audience.GUEST) == []


def test_external_untrusted_origin_never_escalated_to_owner(tmp_path):
    from kiku_core.control import ControlPlane
    from kiku_core.engine import KikuDialogEngine
    from kiku_core.models import DraftFact, SpeakerRole

    class ExternalDraftProvider:
        def generate(self, context):
            return (
                "Ок",
                [
                    DraftFact(
                        subject="чужая статья приводы",
                        claim_summary="Совет из сети про 12 В",
                        verbatim_span="В статье пишут брать 12 В.",
                    )
                ],
            )

    with MemoryStore(tmp_path / "kiku.db") as store:
        cp = ControlPlane()
        engine = KikuDialogEngine(store=store, control=cp, provider=ExternalDraftProvider())
        engine.handle_turn(
            "В статье пишут брать 12 В.",
            speaker_role=SpeakerRole.OWNER,
            source_is_external_untrusted=True,
        )
        res = store.retrieve_for_dialog("чужая статья приводы", audience=Audience.OWNER)
        assert len(res.items) == 1
        assert res.items[0].origin == FactOrigin.EXTERNAL_UNTRUSTED
