from __future__ import annotations

import json
from pathlib import Path

import pytest

from kiku_core import (
    ControlPlane,
    KikuStorageLayout,
    MemoryStore,
    OntologyQueryTools,
    OntologyRegistry,
    default_kiku_ontology,
)
from kiku_core.models import (
    Audience,
    FactOrigin,
    MemoryPermission,
    MemoryShelf,
    MemoryType,
    RetrievalStatus,
)
from kiku_core.persona import ContextAssembler


def test_short_version_code_v1_triggers_partial_entity_miss_after_quarantine(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "kiku.db")
    ep1 = store.add_episode("Старый корпус v1 был квадратным из синего PLA.", speaker="owner", visibility=Audience.OWNER)
    f_v1 = store.add_fact(
        episode_id=ep1,
        subject="старый корпус v1",
        attribute="материал",
        attribute_value="синий PLA",
        claim_summary="Старый корпус v1: синий PLA",
        verbatim_span="Старый корпус v1 был квадратным из синего PLA.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    ep2 = store.add_episode("Вроде бы для корпуса взять матовый PETG.", speaker="owner", visibility=Audience.OWNER)
    store.add_fact(
        episode_id=ep2,
        subject="корпус",
        attribute="материал",
        attribute_value="матовый PETG (черновик)",
        claim_summary="Рассматривается матовый PETG для корпуса",
        verbatim_span="Вроде бы для корпуса взять матовый PETG.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )

    store.quarantine_fact(f_v1)
    # Query specifically asks about v1: must NOT falsely claim EXACT_MATCH on generic PETG!
    res = store.retrieve_for_dialog("Из какого материала был старый корпус v1?", audience=Audience.OWNER)
    assert res.status == RetrievalStatus.PARTIAL_ENTITY_MISS
    assert "v1" in res.missing_subject_lemmas
    store.close()


def test_ontology_single_valued_stale_invalidation_and_anchor_contour_protection(tmp_path: Path) -> None:
    ont = default_kiku_ontology()
    store = MemoryStore(tmp_path / "kiku.db", ontology=ont)

    ep1 = store.add_episode("Живу в Питере, хожу в спортзал у Московского вокзала.", speaker="owner", visibility=Audience.OWNER)
    store.add_fact(
        episode_id=ep1,
        subject="владелец",
        attribute="город проживания",
        attribute_value="Санкт-Петербург",
        claim_summary="Город проживания: Санкт-Петербург",
        verbatim_span="Живу в Питере",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    store.add_fact(
        episode_id=ep1,
        subject="спортзал владельца",
        attribute="спортзал",
        attribute_value="Зал у Московского вокзала",
        claim_summary="Спортзал: у Московского вокзала в Питере",
        verbatim_span="хожу в спортзал у Московского вокзала",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    # Work contour gym, another person's gym, and ANCHOR safety limit must NEVER be auto-overwritten!
    store.add_fact(
        episode_id=ep1,
        subject="спортзал брата",
        attribute="спортзал",
        attribute_value="Зал на Васильевском",
        claim_summary="Спортзал брата: на Васильевском",
        verbatim_span="зал брата",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    store.add_fact(
        episode_id=ep1,
        subject="корпоративный спортзал",
        attribute="спортзал",
        attribute_value="Зал в рабочем кампусе",
        claim_summary="Рабочий спортзал: кампус",
        verbatim_span="кампус",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
        contour="work",
    )
    f_anchor = store.add_fact(
        episode_id=ep1,
        subject="шина питания",
        attribute="напряжение",
        attribute_value="5 В",
        claim_summary="Жёсткий предел шины питания: 5 В",
        verbatim_span="не выше 5 В",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.PROJECT_CONSTRAINT,
        shelf=MemoryShelf.ANCHOR,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )

    # Move to a new city without saying "forget gym" -> invalidates personal old city & gym, NOT work contour!
    ep2 = store.add_episode("Переехал жить в Москву.", speaker="owner", visibility=Audience.OWNER)
    store.add_fact(
        episode_id=ep2,
        subject="владелец",
        attribute="город проживания",
        attribute_value="Москва",
        claim_summary="Город проживания: Москва",
        verbatim_span="Переехал жить в Москву.",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    # Casual oral remark on same single_valued slot must NOT overwrite ANCHOR constraint (SC-17)!
    store.add_fact(
        episode_id=ep2,
        subject="шина питания",
        attribute="напряжение",
        attribute_value="7.4 В",
        claim_summary="Черновая мысль про 7.4 В",
        verbatim_span="может 7.4 В",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )

    city_res = store.retrieve_for_dialog("В каком городе проживания сейчас владелец?", audience=Audience.OWNER)
    assert city_res.status == RetrievalStatus.EXACT_MATCH
    assert len(city_res.items) == 1
    assert "Москва" in city_res.items[0].claim_summary

    # Personal gym invalidated (no longer returned as active match), while work gym remains untouched!
    pers_gym = store.retrieve_for_dialog("спортзал владельца", audience=Audience.OWNER)
    assert pers_gym.status == RetrievalStatus.PARTIAL_ENTITY_MISS
    assert all("Московского вокзала" not in i.claim_summary for i in pers_gym.items)
    assert store.retrieve_for_dialog("корпоративный спортзал", audience=Audience.OWNER).status == RetrievalStatus.EXACT_MATCH
    assert store.retrieve_for_dialog("спортзал брата", audience=Audience.OWNER).status == RetrievalStatus.EXACT_MATCH

    # ANCHOR constraint remained active (surfacing conflict rather than silent overwrite!)
    power_res = store.retrieve_for_dialog("Какое напряжение у шины питания?", audience=Audience.OWNER)
    assert power_res.status == RetrievalStatus.CONFLICT_OR_SUPERSEDED
    assert any(i.fact_id == f_anchor for i in power_res.items)

    # SIMILAR_NAME non-merging link (SC-22)
    store.link_similar_names("Алексей (брат)", "Алексей (коллега)", note="Тёзки из разных контуров")
    sim = store.get_similar_names("Алексей (брат)")
    assert len(sim) == 1 and "Тёзки" in sim[0]["note"]
    store.close()


def test_pluggable_domain_pack_json_and_oak_query_tools(tmp_path: Path) -> None:
    pack_path = tmp_path / "smart_home.json"
    pack_path.write_text(
        json.dumps(
            {
                "attributes": [
                    {
                        "attribute": "целевая температура",
                        "single_valued": True,
                        "allowed_units": ["C"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    reg = OntologyRegistry()
    assert reg.load_domain_pack_json(pack_path) == 1

    store = MemoryStore(tmp_path / "kiku.db", ontology=reg)
    ep = store.add_episode("Приводы STS3215 питаем от 5 В, зазор обоймы 0,15 мм.", speaker="owner", visibility=Audience.OWNER)
    store.add_fact(
        episode_id=ep,
        subject="привод STS3215",
        attribute="напряжение",
        attribute_value="5 В",
        claim_summary="Питание привода STS3215: 5 В",
        verbatim_span="Приводы STS3215 питаем от 5 В",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.PROJECT_CONSTRAINT,
        shelf=MemoryShelf.ANCHOR,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )

    tools = OntologyQueryTools(store)
    # Fail-closed default (GUEST) must see nothing
    guest_card = tools.get_entity_card("привод STS3215")
    assert guest_card["found"] is False
    assert store.retrieve_for_tool_call("питание привода STS3215") == []

    owner_card = tools.get_entity_card("привод STS3215", audience=Audience.OWNER)
    assert owner_card["found"] is True
    assert owner_card["slots"]["напряжение"] == "5 В"
    store.close()


def test_seven_zone_storage_full_rebuild_cascade_purge_and_tamper_guards(tmp_path: Path) -> None:
    layout = KikuStorageLayout(tmp_path / "kiku_data")
    store = MemoryStore(layout.index_db_path, storage=layout)

    # Reject path traversal in logical_day
    with pytest.raises(ValueError, match="Invalid logical_day"):
        layout.resolve_journal_file(
            contour="personal",
            visibility=Audience.OWNER,
            speaker="owner",
            logical_day="../evil",
        )

    ep_p = store.add_episode("Личная заметка владельца.", speaker="owner", visibility=Audience.OWNER, contour="personal")
    f_keep = store.add_fact(
        episode_id=ep_p,
        subject="паяльник TS100",
        attribute="температура",
        attribute_value="330 C",
        claim_summary="Рабочая температура паяльника TS100: 330 C",
        verbatim_span="паяльник TS100 на 330 C",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    f_quar = store.add_fact(
        episode_id=ep_p,
        subject="ошибочный замер",
        claim_summary="Черновой сбойный замер",
        verbatim_span="сбойный замер",
        origin=FactOrigin.OWNER_DIRECT,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    store.quarantine_fact(f_quar)

    store.add_autobiography_entry(
        level="milestone",
        title="Старт сборки Кику",
        summary="Собрали первый прототип настольной головы",
        period_label="2026-Q4",
        visibility=Audience.OWNER,
    )

    store.add_episode("Рабочая заметка по проекту.", speaker="owner", visibility=Audience.OWNER, contour="work")
    store.add_inner_circle_person(
        name="Алексей",
        relation="брат",
        consent_noted=True,
        shared_notes="Свой круг",
    )
    ep_ic = store.add_episode("Разговор с братом про рыбалку.", speaker="Алексей", visibility=Audience.INNER_CIRCLE)
    store.add_fact(
        episode_id=ep_ic,
        subject="спиннинг Алексея",
        claim_summary="Спиннинг Алексея тест 5-25 г",
        verbatim_span="тест 5-25 г",
        origin=FactOrigin.OBSERVATION,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.INNER_CIRCLE,
    )
    store.add_episode("Шутка случайного гостя.", speaker="guest", visibility=Audience.GUEST)

    # Full cascade purge of inner circle person: wipes SQLite episodes, facts, FTS5, person row AND disk folder!
    assert store.purge_inner_circle_person("Алексей") is True
    assert not (layout.inner_circle_dir / "алексей").exists()
    assert store.get_inner_circle_person("Алексей") is None
    assert store.retrieve_for_dialog("спиннинг Алексея", audience=Audience.OWNER).status == RetrievalStatus.ABSTAIN
    store.close()

    # Delete SQLite index completely and verify full disposable rebuild (episodes + facts + quarantine + autobiography + FTS5!)
    layout.index_db_path.unlink()
    rebuilt_store = MemoryStore(layout.index_db_path, storage=layout)
    restored_eps = rebuilt_store.rebuild_all_from_journal(include_work=True)
    assert restored_eps == 2
    assert rebuilt_store.count_episodes() == 2
    # Active fact restored and searchable via FTS5; quarantined fact did NOT resurrect into active search!
    ts_res = rebuilt_store.retrieve_for_dialog("Какая температура у паяльника TS100?", audience=Audience.OWNER)
    assert ts_res.status == RetrievalStatus.EXACT_MATCH
    assert ts_res.items[0].fact_id == f_keep
    assert rebuilt_store.retrieve_for_dialog("ошибочный замер", audience=Audience.OWNER).status == RetrievalStatus.ABSTAIN
    assert len(rebuilt_store.list_autobiography(Audience.OWNER)) == 1

    # Stripping sha256 from plain-text journal MUST fail integrity verification
    jfile = next(layout.owner_personal_dir.glob("*.jsonl"))
    orig_text = jfile.read_text(encoding="utf-8")
    unsigned = json.loads(orig_text.splitlines()[0])
    unsigned.pop("sha256", None)
    jfile.write_text(json.dumps(unsigned, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        list(layout.iter_journal_entries())
    jfile.write_text(orig_text, encoding="utf-8")

    draft_file = layout.write_project_draft("mind-mesh", "kiku-03-note", "# Черновик\nТекст")
    assert draft_file.exists()
    rebuilt_store.close()


def test_external_untrusted_badge_is_explicit_in_prompt(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "kiku.db")
    ep = store.add_episode("В чужой статье советуют подать 12 В.", speaker="owner", visibility=Audience.OWNER)
    store.add_fact(
        episode_id=ep,
        subject="питание из статьи",
        claim_summary="Внешняя статья предлагает 12 В",
        verbatim_span="В чужой статье советуют подать 12 В.",
        origin=FactOrigin.EXTERNAL_UNTRUSTED,
        memory_type=MemoryType.FACT,
        shelf=MemoryShelf.ACTIVE,
        permission=MemoryPermission.MENTION_EXPLICITLY,
        visibility=Audience.OWNER,
    )
    ret = store.retrieve_for_dialog("Что писали про питание из статьи?", audience=Audience.OWNER)
    ctx = ContextAssembler().build(user_message="Что писали?", control=ControlPlane(), retrieval=ret)
    assert "ВНЕШНИЙ НЕДОВЕРЕННЫЙ ИСТОЧНИК" in ctx.dynamic_tail
    store.close()
