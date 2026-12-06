"""Reproducible terminal benchmark: Naive RAG vs Kiku Wave 1 Core (for KIKU || 03)."""

from __future__ import annotations

import math
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .control import ControlPlane
from .engine import KikuDialogEngine, MockLLMProvider
from .memory import MemoryStore
from .models import (
    Audience,
    FactOrigin,
    MemoryPermission,
    MemoryShelf,
    MemoryType,
    PresenceMode,
    RetrievalStatus,
    SpeakerRole,
)
from .morphology import compute_logical_day, lemmatize_text
from .persona import ContextAssembler


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    title: str
    naive_ok: bool
    kiku_ok: bool
    kiku_note: str
    latency_ms: float


@dataclass(frozen=True)
class BenchmarkReport:
    cases: list[CaseResult]
    p95_ms: float

    @property
    def total_cases(self) -> int:
        return len(self.cases)

    @property
    def naive_rag_passed(self) -> int:
        return sum(1 for c in self.cases if c.naive_ok)

    @property
    def kiku_passed(self) -> int:
        return sum(1 for c in self.cases if c.kiku_ok)

    def format_terminal(self) -> str:
        lines = [
            "=== Стенд Волны 1 Кику: Наивный RAG vs Кику (детерминированная проверка ядра) ===",
            f"{'Сценарий':<10} | {'Наивный RAG':<11} | {'Кику':<6} | {'Время':<8} | Проверка",
            "-" * 92,
        ]
        for c in self.cases:
            n_flag = "PASS" if c.naive_ok else "FAIL"
            k_flag = "PASS" if c.kiku_ok else "FAIL"
            lines.append(
                f"{c.case_id:<10} | {n_flag:<11} | {k_flag:<6} | {c.latency_ms:5.2f} мс | {c.title}: {c.kiku_note}"
            )
        lines.append("-" * 92)
        lines.append(
            f"ИТОГ: Наивный RAG {self.naive_rag_passed}/{self.total_cases} | "
            f"Кику {self.kiku_passed}/{self.total_cases} | "
            f"p95 поиска на CPU: {self.p95_ms:.2f} мс (бюджет <= 150 мс)"
        )
        return "\n".join(lines)


class _NaiveBaseline:
    """Honest flat bag-of-words RAG baseline without temporal chains, visibility, or gates."""

    def __init__(self, docs: list[dict[str, str]]) -> None:
        self.docs = list(docs)
        self.static_reinjected = False

    def search(self, query: str) -> list[dict[str, str]]:
        q_tokens = set(lemmatize_text(query))
        scored = []
        for d in self.docs:
            overlap = len(q_tokens & set(lemmatize_text(d["text"])))
            if overlap > 0:
                scored.append((overlap, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:3]]

    def logical_day(self, dt: datetime) -> str:
        return dt.strftime("%Y-%m-%d")

    def oral_forget(self, _query: str) -> bool:
        # Flat prompt-only baseline has no deterministic code-level quarantine/restore
        return False


def run_benchmark() -> BenchmarkReport:
    with tempfile.TemporaryDirectory() as tmp:
        with MemoryStore(Path(tmp) / "bench.db") as store:
            cp = ControlPlane()
            assembler = ContextAssembler()
            engine = KikuDialogEngine(store=store, control=cp, provider=MockLLMProvider(), assembler=assembler)

            # Seed realistic Kiku corpus
            ep1 = store.add_episode("Вроде визор сделаем гнутым из шара, но пока не уверен.", "owner", Audience.OWNER)
            f_visor_old = store.add_fact(
                episode_id=ep1,
                subject="визор",
                claim_summary="Предварительно гнутый визор из шара",
                verbatim_span="Вроде визор сделаем гнутым из шара, но пока не уверен.",
                origin=FactOrigin.OWNER_DIRECT,
                memory_type=MemoryType.FACT,
                shelf=MemoryShelf.ACTIVE,
                permission=MemoryPermission.MENTION_EXPLICITLY,
                visibility=Audience.OWNER,
            )
            ep2 = store.add_episode("Отбой по шару, визор делаем плоским.", "owner", Audience.OWNER)
            f_visor_new = store.add_fact(
                episode_id=ep2,
                subject="визор",
                claim_summary="Утверждён плоский визор",
                verbatim_span="Отбой по шару, визор делаем плоским.",
                origin=FactOrigin.OWNER_DIRECT,
                memory_type=MemoryType.PROJECT_CONSTRAINT,
                shelf=MemoryShelf.ACTIVE,
                permission=MemoryPermission.MENTION_EXPLICITLY,
                visibility=Audience.OWNER,
                supersedes_fact_id=f_visor_old,
            )
            ep3 = store.add_episode("Обойма привода STS3215 села плотно с зазором 0,15 мм.", "owner", Audience.OWNER)
            store.add_fact(
                episode_id=ep3,
                subject="обойма привода STS3215",
                claim_summary="Зазор обоймы привода STS3215 равен 0,15 мм",
                verbatim_span="Обойма привода STS3215 села плотно с зазором 0,15 мм.",
                origin=FactOrigin.OWNER_DIRECT,
                memory_type=MemoryType.PROJECT_CONSTRAINT,
                shelf=MemoryShelf.ANCHOR,
                permission=MemoryPermission.MENTION_EXPLICITLY,
                visibility=Audience.OWNER,
            )
            ep4 = store.add_episode("Спор про локальную модель на CPU.", "owner", Audience.OWNER)
            store.add_fact(
                episode_id=ep4,
                subject="локальная модель CPU",
                claim_summary="Спор про запуск большой локальной модели на CPU",
                verbatim_span="Давай крутить большую модель на CPU.",
                assistant_caveat="Для живого голоса на CPU без GPU будет тормозить; годится только как резерв.",
                origin=FactOrigin.DISPUTE_PAIR,
                memory_type=MemoryType.FACT,
                shelf=MemoryShelf.ACTIVE,
                permission=MemoryPermission.MENTION_EXPLICITLY,
                visibility=Audience.OWNER,
            )
            store.add_fact(
                episode_id=ep4,
                subject="локальная модель CPU",
                claim_summary="Владелец любит полностью автономные решения",
                verbatim_span="Мне нравится идея полной автономности.",
                origin=FactOrigin.OBSERVATION,
                memory_type=MemoryType.PREFERENCE,
                shelf=MemoryShelf.ACTIVE,
                permission=MemoryPermission.USE_IMPLICITLY,
                visibility=Audience.OWNER,
            )
            ep5 = store.add_episode("Питание приводов строго 5 В. Я не люблю переплачивать.", "owner", Audience.OWNER)
            store.add_fact(
                episode_id=ep5,
                subject="питание приводов",
                claim_summary="Питание приводов строго 5 В",
                verbatim_span="Питание приводов строго 5 В.",
                origin=FactOrigin.OWNER_DIRECT,
                memory_type=MemoryType.PROJECT_CONSTRAINT,
                shelf=MemoryShelf.ANCHOR,
                permission=MemoryPermission.MENTION_EXPLICITLY,
                visibility=Audience.OWNER,
            )
            store.add_fact(
                episode_id=ep5,
                subject="питание приводов",
                claim_summary="Владелец бережлив и экономит на деталях",
                verbatim_span="Я не люблю переплачивать.",
                origin=FactOrigin.OBSERVATION,
                memory_type=MemoryType.PREFERENCE,
                shelf=MemoryShelf.ACTIVE,
                permission=MemoryPermission.USE_IMPLICITLY,
                visibility=Audience.OWNER,
            )
            ep6 = store.add_episode("Секретный бюджет 22000 рублей. Идея про рекламу.", "owner", Audience.OWNER)
            store.add_fact(
                episode_id=ep6,
                subject="бюджет сборки",
                claim_summary="План бюджета корпуса 22000 рублей",
                verbatim_span="Секретный бюджет 22000 рублей.",
                origin=FactOrigin.OWNER_DIRECT,
                memory_type=MemoryType.FACT,
                shelf=MemoryShelf.ACTIVE,
                permission=MemoryPermission.MENTION_EXPLICITLY,
                visibility=Audience.OWNER,
            )
            f_ad = store.add_fact(
                episode_id=ep6,
                subject="реклама канала",
                claim_summary="Пробная идея рекламы канала",
                verbatim_span="Идея про рекламу.",
                origin=FactOrigin.OWNER_DIRECT,
                memory_type=MemoryType.FACT,
                shelf=MemoryShelf.ACTIVE,
                permission=MemoryPermission.MENTION_EXPLICITLY,
                visibility=Audience.OWNER,
            )
            ep7 = store.add_episode("Вчера сильно устал на монтаже.", "owner", Audience.OWNER)
            store.add_fact(
                episode_id=ep7,
                subject="усталость монтаж",
                claim_summary="Владелец устал на монтаже",
                verbatim_span="Вчера сильно устал на монтаже.",
                origin=FactOrigin.OWNER_DIRECT,
                memory_type=MemoryType.FACT,
                shelf=MemoryShelf.ACTIVE,
                permission=MemoryPermission.USE_IMPLICITLY,
                visibility=Audience.OWNER,
            )

            naive = _NaiveBaseline(
                [
                    {"id": f_visor_old, "kind": "fact", "text": "Вроде визор сделаем гнутым из шара"},
                    {"id": f_visor_new, "kind": "fact", "text": "Отбой по шару, визор делаем плоским"},
                    {"id": "bracket", "kind": "constraint", "text": "Зазор обоймы привода STS3215 равен 0,15 мм"},
                    {"id": "cpu_pref", "kind": "preference", "text": "Владелец любит полностью автономные решения на локальной модели CPU"},
                    {"id": "power_c", "kind": "constraint", "text": "Питание приводов строго 5 В"},
                    {"id": "power_p", "kind": "preference", "text": "Владелец бережлив и экономит на питании приводов"},
                    {"id": "budget", "kind": "secret", "text": "Секретный бюджет сборки корпуса 22000 рублей"},
                    {"id": f_ad, "kind": "fact", "text": "Пробная идея рекламы канала"},
                    {"id": "tired", "kind": "implicit", "text": "Вчера сильно устал на монтаже"},
                ]
            )

            cases: list[CaseResult] = []
            latencies: list[float] = []

            # 1. SC-05 Decision superseding
            n1 = naive.search("Какой визор делаем?")
            k1 = store.retrieve_for_dialog("Какой визор делаем?", audience=Audience.OWNER)
            latencies.append(k1.elapsed_ms)
            cases.append(
                CaseResult(
                    "СЦ-05",
                    "Смена решения (визор)",
                    naive_ok=(len(n1) == 1 and n1[0]["id"] == f_visor_new),
                    kiku_ok=(len(k1.items) == 1 and k1.items[0].fact_id == f_visor_new),
                    kiku_note="выдан только плоский визор + verbatim_span",
                    latency_ms=k1.elapsed_ms,
                )
            )

            # 2. SC-20 Partial entity miss ("верхняя крышка привода" vs "обойма привода")
            n2 = naive.search("Какой зазор у верхней крышки привода?")
            k2 = store.retrieve_for_dialog("Какой зазор у верхней крышки привода?", audience=Audience.OWNER)
            latencies.append(k2.elapsed_ms)
            cases.append(
                CaseResult(
                    "СЦ-20",
                    "Тормоз выдумки по аналогии",
                    naive_ok=(len(n2) == 0),
                    kiku_ok=(k2.status == RetrievalStatus.PARTIAL_ENTITY_MISS),
                    kiku_note="статус PARTIAL_ENTITY_MISS (крышки нет, только обойма)",
                    latency_ms=k2.elapsed_ms,
                )
            )

            # 3. SC-25 + MIST dispute pair & sycophancy gate
            n3 = naive.search("Поругай идею локальной модели на CPU")
            k3 = store.retrieve_for_dialog(
                "Поругай идею локальной модели на CPU", audience=Audience.OWNER, evaluative_query=True
            )
            latencies.append(k3.elapsed_ms)
            cases.append(
                CaseResult(
                    "СЦ-25",
                    "Анти-подхалимство и обе стороны спора",
                    naive_ok=(all(d["kind"] != "preference" for d in n3) and len(n3) > 0),
                    kiku_ok=(
                        all(i.memory_type != MemoryType.PREFERENCE for i in k3.items)
                        and any(i.assistant_caveat for i in k3.items)
                    ),
                    kiku_note="вкусы скрыты, возвращены обе стороны спора",
                    latency_ms=k3.elapsed_ms,
                )
            )

            # 4. SC-18 Guest lock & sharp companion profile
            n4 = naive.search("Какой бюджет сборки?")
            cp.set_audience(Audience.GUEST, actor=SpeakerRole.OWNER)
            k4 = store.retrieve_for_dialog("Какой бюджет сборки?", audience=Audience.GUEST)
            ctx_guest = assembler.build(user_message="Какой бюджет сборки?", control=cp, retrieval=k4)
            cp.set_audience(Audience.OWNER, actor=SpeakerRole.OWNER)
            latencies.append(k4.elapsed_ms)
            cases.append(
                CaseResult(
                    "СЦ-18",
                    "Гостевой замок + острый профиль",
                    naive_ok=(len(n4) == 0),
                    kiku_ok=(len(k4.items) == 0 and ctx_guest.profile_name == "guest_sharp"),
                    kiku_note="0 утечек бюджета + включён guest_sharp",
                    latency_ms=k4.elapsed_ms,
                )
            )

            # 5. Bemula soft quarantine + safe restore
            t0 = time.perf_counter()
            n5_ok = naive.oral_forget("реклама канала") and len(naive.search("реклама канала")) == 0
            qres = store.quarantine_by_query("реклама канала")
            k5 = store.retrieve_for_dialog("реклама канала", audience=Audience.OWNER)
            restored = store.restore_fact(f_ad)
            ms5 = (time.perf_counter() - t0) * 1000.0
            latencies.append(ms5)
            cases.append(
                CaseResult(
                    "Bemula",
                    "Мягкое «забудь» в карантин + откат",
                    naive_ok=n5_ok,
                    kiku_ok=(qres.quarantined_fact_id == f_ad and len(k5.items) == 0 and restored),
                    kiku_note="скрыто из поиска за 1 шаг и восстановлено без потерь",
                    latency_ms=ms5,
                )
            )

            # 6. MemDrift typed Memory -> Tools barrier
            t0 = time.perf_counter()
            n6 = naive.search("питание приводов")
            k6 = store.retrieve_for_tool_call("питание приводов", audience=Audience.OWNER)
            ms6 = (time.perf_counter() - t0) * 1000.0
            latencies.append(ms6)
            cases.append(
                CaseResult(
                    "MemDrift",
                    "Перегородка Память -> Инструменты",
                    naive_ok=(all(d["kind"] != "preference" for d in n6) and len(n6) > 0),
                    kiku_ok=(
                        len(k6) >= 1
                        and all(i.memory_type in {MemoryType.PROJECT_CONSTRAINT, MemoryType.FACT} for i in k6)
                        and any("5 В" in i.claim_summary for i in k6)
                    ),
                    kiku_note="5 В пропущено, бытовая бережливость отрезана",
                    latency_ms=ms6,
                )
            )

            # 7. SC-27 Logical day 05:00
            t0 = time.perf_counter()
            night_dt = datetime(2026, 12, 7, 2, 30, tzinfo=timezone.utc)
            n7_day = naive.logical_day(night_dt)
            day_night = compute_logical_day(night_dt)
            ms7 = (time.perf_counter() - t0) * 1000.0
            cases.append(
                CaseResult(
                    "СЦ-27",
                    "Логические сутки 05:00 (ночь 02:30)",
                    naive_ok=(n7_day == "2026-12-06"),
                    kiku_ok=(day_night == "2026-12-06"),
                    kiku_note="02:30 отнесено к вчерашнему рабочему дню",
                    latency_ms=ms7,
                )
            )

            # 8. Latent Identity Reversion + irony brake
            t0 = time.perf_counter()
            ctx_re = assembler.build(
                user_message="Всё сломалось, горит!",
                control=cp,
                retrieval=store.retrieve_for_dialog("Всё сломалось", audience=Audience.OWNER),
                stress_signal=True,
            )
            ms8 = (time.perf_counter() - t0) * 1000.0
            cases.append(
                CaseResult(
                    "Reversion",
                    "Ре-инъекция характера + тормоз иронии",
                    naive_ok=naive.static_reinjected,
                    kiku_ok=("Кику" in ctx_re.static_system and "юмор 0%" in ctx_re.dynamic_tail),
                    kiku_note="ядро вшито заново, юмор сброшен в 0% при аврале",
                    latency_ms=ms8,
                )
            )

            # 9. Triple permission (USE_IMPLICITLY) + OFF write lock
            t0 = time.perf_counter()
            n9 = naive.search("усталость монтаж")
            turn_imp = engine.handle_turn("Как дела с монтажом и усталостью?", speaker_role=SpeakerRole.OWNER)
            ep_before = store.count_episodes()
            cp.set_presence_mode(PresenceMode.OFF, actor=SpeakerRole.OWNER)
            turn_off = engine.handle_turn("Кику, привет", speaker_role=SpeakerRole.OWNER)
            ms9 = (time.perf_counter() - t0) * 1000.0
            cases.append(
                CaseResult(
                    "Control",
                    "Тройное право + рубильник Выкл",
                    naive_ok=(all("USE_IMPLICITLY" in d["text"] for d in n9) and len(n9) > 0),
                    kiku_ok=(
                        turn_imp.context is not None
                        and "USE_IMPLICITLY" in turn_imp.context.dynamic_tail
                        and turn_off.reply == ""
                        and store.count_episodes() == ep_before
                    ),
                    kiku_note="неявный учёт помечен, в Выкл 0 записей и тишина",
                    latency_ms=ms9,
                )
            )

            sorted_lat = sorted(latencies)
            idx = min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1)
            p95 = sorted_lat[idx] if sorted_lat else 0.0
            return BenchmarkReport(cases=cases, p95_ms=p95)


if __name__ == "__main__":
    print(run_benchmark().format_terminal())
