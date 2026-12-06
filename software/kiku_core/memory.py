from __future__ import annotations

import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Protocol

from .models import (
    Audience,
    FactOrigin,
    FactRecord,
    InnerCirclePerson,
    MemoryPermission,
    MemoryShelf,
    MemoryType,
    QuarantineResult,
    RetrievalResult,
    RetrievalStatus,
    SearchDepth,
)
from .morphology import (
    GENERIC_ATTRIBUTE_LEMMAS,
    compute_logical_day,
    extract_codes,
    extract_entity_lemmas,
    lemmatize_text,
)
from .ontology import OntologyRegistry, normalize_slot_name

if TYPE_CHECKING:
    from .storage import KikuStorageLayout


class VectorScorer(Protocol):
    """Optional extension hook for Wave 2 dense embeddings (kept empty in Wave 1)."""

    def score(self, query: str, fact_ids: list[str]) -> dict[str, float]:
        ...


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _allowed_visibilities(audience: Audience) -> tuple[str, ...]:
    """Fail-closed visibility filter: guests NEVER see owner or inner_circle data."""
    if audience == Audience.OWNER:
        return (Audience.OWNER.value, Audience.INNER_CIRCLE.value, Audience.GUEST.value)
    if audience == Audience.INNER_CIRCLE:
        return (Audience.INNER_CIRCLE.value, Audience.GUEST.value)
    return (Audience.GUEST.value,)


class MemoryStore:
    """Single-file SQLite WAL + FTS5 five-shelf memory store with soft quarantine."""

    def __init__(
        self,
        db_path: str | Path,
        vector_scorer: Optional[VectorScorer] = None,
        storage: Optional["KikuStorageLayout"] = None,
        ontology: Optional[OntologyRegistry] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_scorer = vector_scorer
        self.storage = storage
        self.ontology = ontology
        self.contour_version: int = 1
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                occurred_at TEXT NOT NULL,
                logical_day TEXT NOT NULL,
                speaker TEXT NOT NULL,
                contour TEXT NOT NULL DEFAULT 'personal',
                visibility TEXT NOT NULL,
                verbatim_text TEXT NOT NULL,
                quarantined_at TEXT
            );

            CREATE TABLE IF NOT EXISTS facts (
                fact_id TEXT PRIMARY KEY,
                episode_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                subject_lemmas TEXT NOT NULL,
                attribute TEXT,
                attribute_normalized TEXT,
                attribute_value TEXT,
                claim_summary TEXT NOT NULL,
                verbatim_span TEXT NOT NULL,
                assistant_caveat TEXT,
                origin TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                shelf TEXT NOT NULL,
                permission TEXT NOT NULL,
                visibility TEXT NOT NULL,
                contour TEXT NOT NULL DEFAULT 'personal',
                source_file TEXT,
                valid_from TEXT NOT NULL,
                valid_until TEXT,
                superseded_by TEXT,
                quarantined_at TEXT,
                FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                fact_id UNINDEXED,
                entity_attr_keys,
                lemmas,
                exact_codes,
                verbatim_span,
                tokenize='unicode61 tokenchars ''-_'''
            );

            CREATE TABLE IF NOT EXISTS autobiography (
                entry_id TEXT PRIMARY KEY,
                level TEXT NOT NULL, -- life_period | general_event | milestone
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                period_label TEXT NOT NULL,
                visibility TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS inner_circle_people (
                person_id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                relation TEXT NOT NULL,
                consent_noted INTEGER NOT NULL,
                shared_notes TEXT NOT NULL,
                visibility TEXT NOT NULL DEFAULT 'inner_circle',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS failure_events (
                event_id TEXT PRIMARY KEY,
                occurred_at TEXT NOT NULL,
                logical_day TEXT NOT NULL,
                category TEXT NOT NULL,
                details TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ingested_sources (
                file_path TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                ingested_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS similar_names (
                person_a TEXT NOT NULL,
                person_b TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (person_a, person_b)
            );
            """
        )
        self._conn.commit()

    def add_episode(
        self,
        verbatim_text: str,
        speaker: str,
        visibility: Audience,
        occurred_at: Optional[datetime] = None,
        contour: str = "personal",
        mirror_to_journal: bool = True,
    ) -> str:
        dt = occurred_at or _utc_now()
        iso_dt = _iso(dt)
        lday = compute_logical_day(dt)
        ep_id = f"ep_{uuid.uuid4().hex[:10]}"
        self._conn.execute(
            """
            INSERT INTO episodes (episode_id, occurred_at, logical_day, speaker, contour, visibility, verbatim_text)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (ep_id, iso_dt, lday, speaker, contour, visibility.value, verbatim_text),
        )
        self._conn.commit()
        if self.storage is not None and mirror_to_journal:
            self.storage.append_journal_episode(
                episode_id=ep_id,
                occurred_at=iso_dt,
                logical_day=lday,
                speaker=speaker,
                contour=contour,
                visibility=visibility,
                verbatim_text=verbatim_text,
            )
        return ep_id

    def rebuild_episodes_from_journal(self, *, include_work: bool = True) -> int:
        """Restore episodes table from plain-text 7-zone JSONL journals (disposable SQLite rebuild)."""
        if self.storage is None:
            return 0
        restored = 0
        for entry in self.storage.iter_journal_entries(include_work=include_work):
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO episodes
                (episode_id, occurred_at, logical_day, speaker, contour, visibility, verbatim_text)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.episode_id,
                    entry.occurred_at,
                    entry.logical_day,
                    entry.speaker,
                    entry.contour,
                    entry.visibility,
                    entry.verbatim_text,
                ),
            )
            if cur.rowcount > 0:
                restored += 1
        self._conn.commit()
        return restored

    def rebuild_all_from_journal(self, *, include_work: bool = True) -> int:
        """Full disposable SQLite rebuild: restores episodes, facts (+quarantine/delete state), autobiography, and FTS5."""
        if self.storage is None:
            return 0
        restored = self.rebuild_episodes_from_journal(include_work=include_work)

        # Replay fact event log deterministically
        for ev in self.storage.iter_fact_events(include_work=include_work):
            op = ev.get("op")
            fid = ev.get("fact_id", "")
            if op == "insert" and fid:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO facts (
                        fact_id, episode_id, subject, subject_lemmas, attribute, attribute_normalized, attribute_value,
                        claim_summary, verbatim_span, assistant_caveat, origin, memory_type, shelf, permission,
                        visibility, contour, source_file, valid_from, valid_until, superseded_by, quarantined_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        fid,
                        ev["episode_id"],
                        ev["subject"],
                        ev["subject_lemmas"],
                        ev.get("attribute"),
                        ev.get("attribute_normalized"),
                        ev.get("attribute_value"),
                        ev["claim_summary"],
                        ev["verbatim_span"],
                        ev.get("assistant_caveat"),
                        ev["origin"],
                        ev["memory_type"],
                        ev["shelf"],
                        ev["permission"],
                        ev["visibility"],
                        ev.get("contour", "personal"),
                        ev.get("source_file"),
                        ev["valid_from"],
                        ev.get("valid_until"),
                        ev.get("superseded_by"),
                    ),
                )
                for old_fid in ev.get("superseded_fact_ids", []):
                    self._conn.execute(
                        "UPDATE facts SET superseded_by = ?, valid_until = ? WHERE fact_id = ?",
                        (fid, ev["valid_from"], old_fid),
                    )
            elif op == "quarantine" and fid:
                self._conn.execute(
                    "UPDATE facts SET quarantined_at = ? WHERE fact_id = ?",
                    (ev.get("quarantined_at", _iso(_utc_now())), fid),
                )
            elif op == "restore" and fid:
                self._conn.execute("UPDATE facts SET quarantined_at = NULL WHERE fact_id = ?", (fid,))
            elif op == "hard_delete" and fid:
                self._conn.execute("DELETE FROM facts WHERE fact_id = ?", (fid,))

        for auto in self.storage.iter_autobiography_entries():
            self._conn.execute(
                """
                INSERT OR IGNORE INTO autobiography (entry_id, level, title, summary, period_label, visibility, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    auto["entry_id"],
                    auto["level"],
                    auto["title"],
                    auto["summary"],
                    auto["period_label"],
                    auto["visibility"],
                    auto["created_at"],
                ),
            )

        self._conn.commit()
        self.rebuild_fts_index()
        return restored

    def add_fact(
        self,
        *,
        episode_id: str,
        subject: str,
        claim_summary: str,
        verbatim_span: str,
        origin: FactOrigin,
        memory_type: MemoryType,
        shelf: MemoryShelf,
        permission: MemoryPermission,
        visibility: Audience,
        assistant_caveat: Optional[str] = None,
        attribute: Optional[str] = None,
        attribute_value: Optional[str] = None,
        contour: str = "personal",
        source_file: Optional[str] = None,
        mirror_to_journal: bool = True,
        valid_from: Optional[datetime] = None,
        valid_until: Optional[datetime] = None,
        supersedes_fact_id: Optional[str] = None,
    ) -> str:
        dt = valid_from or _utc_now()
        iso_dt = _iso(dt)
        fact_id = f"fact_{uuid.uuid4().hex[:10]}"
        subj_lemmas = " ".join(sorted(set(lemmatize_text(subject))))
        attr_norm = normalize_slot_name(attribute) if attribute else None

        # Deterministic STALE ontology conflict resolution (<0.5 ms, 0 LLM calls)
        # Never overwrites CANON_DOC (ADR-0032) or ANCHOR constraints (SC-17), and scopes by subject + contour!
        superseded_ids: list[str] = []
        subj_set = set(subj_lemmas.split())
        if self.ontology is not None and origin == FactOrigin.OWNER_DIRECT and attr_norm:
            rule = self.ontology.get_rule(attribute)
            if rule is not None:
                if rule.single_valued:
                    old_rows = self._conn.execute(
                        """
                        SELECT fact_id FROM facts
                        WHERE subject_lemmas = ? AND attribute_normalized = ?
                          AND origin != 'canon_doc' AND shelf != 'anchor'
                          AND contour = ? AND visibility = ?
                          AND superseded_by IS NULL AND quarantined_at IS NULL
                        """,
                        (subj_lemmas, attr_norm, contour, visibility.value),
                    ).fetchall()
                    for r in old_rows:
                        superseded_ids.append(str(r["fact_id"]))
                if rule.normalized_invalidates and subj_set:
                    inv_ph = ",".join("?" for _ in rule.normalized_invalidates)
                    cand_rows = self._conn.execute(
                        f"""
                        SELECT fact_id, subject_lemmas FROM facts
                        WHERE attribute_normalized IN ({inv_ph})
                          AND origin != 'canon_doc' AND shelf != 'anchor'
                          AND contour = ? AND visibility = ?
                          AND superseded_by IS NULL AND quarantined_at IS NULL
                        """,
                        (*rule.normalized_invalidates, contour, visibility.value),
                    ).fetchall()
                    for r in cand_rows:
                        if set(str(r["subject_lemmas"]).split()) & subj_set:
                            superseded_ids.append(str(r["fact_id"]))

        if supersedes_fact_id and supersedes_fact_id not in superseded_ids:
            superseded_ids.append(supersedes_fact_id)

        self._conn.execute(
            """
            INSERT INTO facts (
                fact_id, episode_id, subject, subject_lemmas, attribute, attribute_normalized, attribute_value,
                claim_summary, verbatim_span,
                assistant_caveat, origin, memory_type, shelf, permission, visibility, contour, source_file,
                valid_from, valid_until, superseded_by, quarantined_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                fact_id,
                episode_id,
                subject,
                subj_lemmas,
                attribute,
                attr_norm,
                attribute_value,
                claim_summary,
                verbatim_span,
                assistant_caveat,
                origin.value,
                memory_type.value,
                shelf.value,
                permission.value,
                visibility.value,
                contour,
                source_file,
                iso_dt,
                _iso(valid_until) if valid_until else None,
            ),
        )
        if superseded_ids:
            sup_ph = ",".join("?" for _ in superseded_ids)
            self._conn.execute(
                f"UPDATE facts SET superseded_by = ?, valid_until = ? WHERE fact_id IN ({sup_ph})",
                (fact_id, iso_dt, *superseded_ids),
            )
        self._index_fact_fts(
            fact_id,
            subject,
            claim_summary,
            verbatim_span,
            assistant_caveat,
            attribute=attribute,
            attribute_value=attribute_value,
        )
        self._conn.commit()

        if self.storage is not None and mirror_to_journal:
            ep_row = self._conn.execute(
                "SELECT speaker FROM episodes WHERE episode_id = ?", (episode_id,)
            ).fetchone()
            sp_name = str(ep_row["speaker"]) if ep_row else "owner"
            self.storage.append_fact_event(
                {
                    "op": "insert",
                    "fact_id": fact_id,
                    "episode_id": episode_id,
                    "subject": subject,
                    "subject_lemmas": subj_lemmas,
                    "attribute": attribute,
                    "attribute_normalized": attr_norm,
                    "attribute_value": attribute_value,
                    "claim_summary": claim_summary,
                    "verbatim_span": verbatim_span,
                    "assistant_caveat": assistant_caveat,
                    "origin": origin.value,
                    "memory_type": memory_type.value,
                    "shelf": shelf.value,
                    "permission": permission.value,
                    "visibility": visibility.value,
                    "contour": contour,
                    "source_file": source_file,
                    "valid_from": iso_dt,
                    "valid_until": _iso(valid_until) if valid_until else None,
                    "superseded_by": None,
                    "superseded_fact_ids": superseded_ids,
                },
                visibility=visibility,
                speaker=sp_name,
            )
        return fact_id

    def _index_fact_fts(
        self,
        fact_id: str,
        subject: str,
        claim_summary: str,
        verbatim_span: str,
        assistant_caveat: Optional[str],
        attribute: Optional[str] = None,
        attribute_value: Optional[str] = None,
    ) -> None:
        key_part = f"{subject} {attribute or ''}".strip()
        entity_attr_keys = " ".join(lemmatize_text(key_part))
        combined = f"{subject} {attribute or ''} {attribute_value or ''} {claim_summary} {verbatim_span} {assistant_caveat or ''}"
        lemmas = " ".join(lemmatize_text(combined))
        codes = " ".join(extract_codes(combined))
        self._conn.execute("DELETE FROM facts_fts WHERE fact_id = ?", (fact_id,))
        self._conn.execute(
            "INSERT INTO facts_fts (fact_id, entity_attr_keys, lemmas, exact_codes, verbatim_span) VALUES (?, ?, ?, ?, ?)",
            (fact_id, entity_attr_keys, lemmas, codes, verbatim_span),
        )

    def rebuild_fts_index(self) -> int:
        """Rebuild FTS5 strictly excluding quarantined facts (no zombie resurrection)."""
        self._conn.execute("DELETE FROM facts_fts;")
        rows = self._conn.execute(
            """
            SELECT fact_id, subject, attribute, attribute_value, claim_summary, verbatim_span, assistant_caveat
            FROM facts
            WHERE quarantined_at IS NULL
            """
        ).fetchall()
        for r in rows:
            self._index_fact_fts(
                r["fact_id"],
                r["subject"],
                r["claim_summary"],
                r["verbatim_span"],
                r["assistant_caveat"],
                attribute=r["attribute"],
                attribute_value=r["attribute_value"],
            )
        self._conn.commit()
        return len(rows)

    def quarantine_fact(self, fact_id: str) -> bool:
        """Soft-hide a fact (recoverable quarantine), immediately purging it from FTS5."""
        now = _iso(_utc_now())
        meta = self._conn.execute(
            """
            SELECT f.visibility, f.contour, e.speaker
            FROM facts f JOIN episodes e ON e.episode_id = f.episode_id
            WHERE f.fact_id = ? AND f.quarantined_at IS NULL
            """,
            (fact_id,),
        ).fetchone()
        cur = self._conn.execute(
            "UPDATE facts SET quarantined_at = ? WHERE fact_id = ? AND quarantined_at IS NULL",
            (now, fact_id),
        )
        self._conn.execute("DELETE FROM facts_fts WHERE fact_id = ?", (fact_id,))
        if cur.rowcount > 0:
            self.contour_version += 1
            self._conn.commit()
            if self.storage is not None and meta is not None:
                self.storage.append_fact_event(
                    {"op": "quarantine", "fact_id": fact_id, "quarantined_at": now, "contour": meta["contour"]},
                    visibility=Audience(meta["visibility"]),
                    speaker=str(meta["speaker"]),
                )
            return True
        self._conn.commit()
        return False

    def restore_fact(self, fact_id: str) -> bool:
        """Restore a soft-quarantined fact back into active memory and FTS5."""
        row = self._conn.execute(
            """
            SELECT f.fact_id, f.subject, f.attribute, f.attribute_value, f.claim_summary,
                   f.verbatim_span, f.assistant_caveat, f.visibility, f.contour, e.speaker
            FROM facts f JOIN episodes e ON e.episode_id = f.episode_id
            WHERE f.fact_id = ? AND f.quarantined_at IS NOT NULL
            """,
            (fact_id,),
        ).fetchone()
        if row is None:
            return False
        self._conn.execute("UPDATE facts SET quarantined_at = NULL WHERE fact_id = ?", (fact_id,))
        self._index_fact_fts(
            row["fact_id"],
            row["subject"],
            row["claim_summary"],
            row["verbatim_span"],
            row["assistant_caveat"],
            attribute=row["attribute"],
            attribute_value=row["attribute_value"],
        )
        self.contour_version += 1
        self._conn.commit()
        if self.storage is not None:
            self.storage.append_fact_event(
                {"op": "restore", "fact_id": fact_id, "contour": row["contour"]},
                visibility=Audience(row["visibility"]),
                speaker=str(row["speaker"]),
            )
        return True

    def hard_delete_fact(self, fact_id: str, *, confirmed_by_owner: bool) -> bool:
        """Permanent deletion: strictly forbidden without explicit manual owner confirmation."""
        if not confirmed_by_owner:
            raise PermissionError("Permanent deletion requires explicit manual confirmation by owner.")
        meta = self._conn.execute(
            """
            SELECT f.visibility, f.contour, e.speaker
            FROM facts f JOIN episodes e ON e.episode_id = f.episode_id
            WHERE f.fact_id = ?
            """,
            (fact_id,),
        ).fetchone()
        self._conn.execute("DELETE FROM facts_fts WHERE fact_id = ?", (fact_id,))
        cur = self._conn.execute("DELETE FROM facts WHERE fact_id = ?", (fact_id,))
        if cur.rowcount > 0:
            self.contour_version += 1
            self._conn.commit()
            if self.storage is not None and meta is not None:
                self.storage.append_fact_event(
                    {"op": "hard_delete", "fact_id": fact_id, "contour": meta["contour"]},
                    visibility=Audience(meta["visibility"]),
                    speaker=str(meta["speaker"]),
                )
            return True
        self._conn.commit()
        return False

    def quarantine_by_query(self, query: str) -> QuarantineResult:
        """Fail-closed soft quarantine: if >1 fact matches, delete nothing and list candidates."""
        direct = self._conn.execute(
            "SELECT * FROM facts WHERE fact_id = ? AND quarantined_at IS NULL",
            (query.strip(),),
        ).fetchone()
        if direct is not None:
            self.quarantine_fact(direct["fact_id"])
            return QuarantineResult(
                quarantined_fact_id=direct["fact_id"],
                message=f"Скрыл запись {direct['fact_id']} в карантин (можно вернуть).",
            )

        candidates = self._search_raw_candidates(
            query=query,
            audience=Audience.OWNER,
            include_history=False,
            include_retain_only=True,
            limit=5,
        )
        if not candidates:
            return QuarantineResult(message="Подходящих активных записей не нашёл.")
        if len(candidates) == 1:
            fid = candidates[0].fact_id
            self.quarantine_fact(fid)
            return QuarantineResult(
                quarantined_fact_id=fid,
                message=f"Скрыл в карантин: {candidates[0].claim_summary} ({fid}).",
            )
        lines = "; ".join(f"{c.fact_id}: {c.claim_summary}" for c in candidates)
        return QuarantineResult(
            quarantined_fact_id=None,
            ambiguous_candidates=candidates,
            message=f"Нашёл несколько записей, вслепую не скрываю: {lines}. Укажи точный номер.",
        )

    def add_autobiography_entry(
        self,
        *,
        level: str,
        title: str,
        summary: str,
        period_label: str,
        visibility: Audience = Audience.OWNER,
    ) -> str:
        if level not in {"life_period", "general_event", "milestone"}:
            raise ValueError(f"Unsupported autobiography level: {level}")
        eid = f"auto_{uuid.uuid4().hex[:10]}"
        created = _iso(_utc_now())
        self._conn.execute(
            """
            INSERT INTO autobiography (entry_id, level, title, summary, period_label, visibility, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (eid, level, title, summary, period_label, visibility.value, created),
        )
        self._conn.commit()
        if self.storage is not None and visibility != Audience.GUEST:
            self.storage.append_autobiography_entry(
                {
                    "entry_id": eid,
                    "level": level,
                    "title": title,
                    "summary": summary,
                    "period_label": period_label,
                    "visibility": visibility.value,
                    "created_at": created,
                }
            )
        return eid

    def list_autobiography(self, audience: Audience) -> list[dict[str, str]]:
        vis = _allowed_visibilities(audience)
        placeholders = ",".join("?" for _ in vis)
        rows = self._conn.execute(
            f"SELECT entry_id, level, title, summary, period_label FROM autobiography WHERE visibility IN ({placeholders}) ORDER BY created_at ASC",
            vis,
        ).fetchall()
        return [dict(r) for r in rows]

    def add_inner_circle_person(
        self,
        *,
        name: str,
        relation: str,
        consent_noted: bool,
        shared_notes: str,
    ) -> str:
        pid = f"person_{uuid.uuid4().hex[:8]}"
        self._conn.execute(
            """
            INSERT OR REPLACE INTO inner_circle_people
            (person_id, name, relation, consent_noted, shared_notes, visibility, created_at)
            VALUES (?, ?, ?, ?, ?, 'inner_circle', ?)
            """,
            (pid, name, relation, 1 if consent_noted else 0, shared_notes, _iso(_utc_now())),
        )
        self._conn.commit()
        return pid

    def get_inner_circle_person(
        self,
        name: str,
        *,
        audience: Audience = Audience.INNER_CIRCLE,
    ) -> Optional[InnerCirclePerson]:
        vis = _allowed_visibilities(audience)
        placeholders = ",".join("?" for _ in vis)
        row = self._conn.execute(
            f"SELECT * FROM inner_circle_people WHERE lower(name) = lower(?) AND visibility IN ({placeholders})",
            (name.strip(), *vis),
        ).fetchone()
        if row is None:
            return None
        return InnerCirclePerson(
            person_id=row["person_id"],
            name=row["name"],
            relation=row["relation"],
            consent_noted=bool(row["consent_noted"]),
            shared_notes=row["shared_notes"],
        )

    def count_failure_events(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM failure_events").fetchone()[0])

    def log_failure_event(self, category: str, details: str, occurred_at: Optional[datetime] = None) -> str:
        dt = occurred_at or _utc_now()
        ev_id = f"fail_{uuid.uuid4().hex[:10]}"
        self._conn.execute(
            "INSERT INTO failure_events (event_id, occurred_at, logical_day, category, details) VALUES (?, ?, ?, ?, ?)",
            (ev_id, _iso(dt), compute_logical_day(dt), category, details),
        )
        self._conn.commit()
        return ev_id

    def count_episodes(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def count_facts(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])

    def export_readable_summary(self, audience: Audience = Audience.OWNER) -> list[dict[str, str]]:
        """Transparent human-readable inspection of active facts ('open diary')."""
        vis = _allowed_visibilities(audience)
        placeholders = ",".join("?" for _ in vis)
        rows = self._conn.execute(
            f"""
            SELECT fact_id, subject, claim_summary, memory_type, permission, shelf, visibility
            FROM facts
            WHERE quarantined_at IS NULL AND superseded_by IS NULL AND visibility IN ({placeholders})
            ORDER BY valid_from DESC
            """,
            vis,
        ).fetchall()
        return [dict(r) for r in rows]

    def _row_to_fact(self, r: sqlite3.Row, score: float = 0.0, partial_neighbor: bool = False) -> FactRecord:
        return FactRecord(
            fact_id=r["fact_id"],
            episode_id=r["episode_id"],
            subject=r["subject"],
            claim_summary=r["claim_summary"],
            verbatim_span=r["verbatim_span"],
            assistant_caveat=r["assistant_caveat"],
            origin=FactOrigin(r["origin"]),
            memory_type=MemoryType(r["memory_type"]),
            shelf=MemoryShelf(r["shelf"]),
            permission=MemoryPermission(r["permission"]),
            visibility=Audience(r["visibility"]),
            valid_from=r["valid_from"],
            valid_until=r["valid_until"],
            superseded_by=r["superseded_by"],
            quarantined_at=r["quarantined_at"],
            score=score,
            partial_neighbor=partial_neighbor,
            attribute=r["attribute"],
            attribute_value=r["attribute_value"],
        )

    def _search_raw_candidates(
        self,
        *,
        query: str,
        audience: Audience,
        include_history: bool,
        include_retain_only: bool = False,
        allowed_memory_types: Optional[set[MemoryType]] = None,
        exclude_preferences: bool = False,
        limit: int = 5,
    ) -> list[FactRecord]:
        lemmas = lemmatize_text(query)
        codes = extract_codes(query)
        terms = list(dict.fromkeys(lemmas + [c.lower() for c in codes]))
        if not terms:
            return []

        fts_expr = " OR ".join(f'"{t}"' for t in terms)
        vis = _allowed_visibilities(audience)
        vis_ph = ",".join("?" for _ in vis)

        where = [f"f.visibility IN ({vis_ph})", "f.quarantined_at IS NULL"]
        params: list[object] = [fts_expr, *vis]

        if not include_history:
            where.append("f.superseded_by IS NULL")
            where.append("f.shelf IN ('anchor', 'active')")
        if not include_retain_only:
            where.append("f.permission != ?")
            params.append(MemoryPermission.RETAIN_ONLY.value)
        if exclude_preferences:
            where.append("f.memory_type != ?")
            params.append(MemoryType.PREFERENCE.value)
        if allowed_memory_types is not None:
            mt_vals = sorted(m.value for m in allowed_memory_types)
            mt_ph = ",".join("?" for _ in mt_vals)
            where.append(f"f.memory_type IN ({mt_ph})")
            params.extend(mt_vals)

        sql = f"""
            SELECT f.*, bm25(facts_fts) AS rank_score
            FROM facts_fts
            JOIN facts f ON f.fact_id = facts_fts.fact_id
            WHERE facts_fts MATCH ? AND {' AND '.join(where)}
            ORDER BY rank_score ASC
            LIMIT ?
        """
        params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        items = [self._row_to_fact(r, score=float(-r["rank_score"])) for r in rows]

        if self.vector_scorer is not None and items:
            vec_scores = self.vector_scorer.score(query, [i.fact_id for i in items])
            items = sorted(
                (
                    FactRecord(**{**i.__dict__, "score": i.score + vec_scores.get(i.fact_id, 0.0)})
                    for i in items
                ),
                key=lambda x: x.score,
                reverse=True,
            )
        return items

    def retrieve_for_dialog(
        self,
        query: str,
        audience: Audience = Audience.OWNER,
        *,
        evaluative_query: bool = False,
        include_history: bool = False,
        depth: SearchDepth = SearchDepth.FAST,
        limit: int = 5,
    ) -> RetrievalResult:
        """Two-speed dialog retrieval with strict visibility, Router Gate, and Subject Coverage Check."""
        t0 = time.perf_counter()
        eff_limit = min(limit, 5) if depth == SearchDepth.FAST else min(max(limit, 8), 10)
        candidates = self._search_raw_candidates(
            query=query,
            audience=audience,
            include_history=include_history,
            include_retain_only=False,
            exclude_preferences=evaluative_query,
            limit=eff_limit,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0

        if not candidates:
            return RetrievalResult(status=RetrievalStatus.ABSTAIN, items=[], depth=depth, elapsed_ms=elapsed)

        # Deterministic Subject Coverage Check (prevents SC-20 analogy hallucination):
        # EVERY core entity lemma in the question must be covered by the candidate,
        # not just 1 out of 2 (e.g., "крышка привода" must NOT match "обойма привода").
        query_entities = extract_entity_lemmas(query)
        query_all_lemmas = set(lemmatize_text(query))
        if query_entities:
            covered_items: list[FactRecord] = []
            missing_union: list[str] = []
            for item in candidates:
                item_subject_lemmas = set(lemmatize_text(item.subject))
                item_all_lemmas = set(lemmatize_text(f"{item.subject} {item.claim_summary} {item.verbatim_span}"))
                missing_for_item = [e for e in query_entities if e not in item_subject_lemmas and e not in item_all_lemmas]
                if not missing_for_item:
                    covered_items.append(item)
                else:
                    for e in missing_for_item:
                        if e not in missing_union:
                            missing_union.append(e)

            if not covered_items:
                # Partial overlap (either on a generic attribute like "зазор" or one shared noun like "привод")
                # triggers PARTIAL_ENTITY_MISS with explicit missing entities.
                shared_generic = query_all_lemmas & GENERIC_ATTRIBUTE_LEMMAS
                best_item_lemmas = set(lemmatize_text(f"{candidates[0].subject} {candidates[0].claim_summary}"))
                partial_overlap = bool(shared_generic) or bool(set(query_entities) & best_item_lemmas)
                if partial_overlap:
                    neighbor = FactRecord(**{**candidates[0].__dict__, "partial_neighbor": True})
                    return RetrievalResult(
                        status=RetrievalStatus.PARTIAL_ENTITY_MISS,
                        items=[neighbor],
                        depth=depth,
                        elapsed_ms=elapsed,
                        missing_subject_lemmas=missing_union or query_entities,
                    )
                return RetrievalResult(
                    status=RetrievalStatus.ABSTAIN,
                    items=[],
                    depth=depth,
                    elapsed_ms=elapsed,
                    missing_subject_lemmas=query_entities,
                )
            candidates = covered_items

        # Detect both explicit dispute/superseded chains AND >1 active fact sharing a normalized subject (SC-13)
        subject_counts: dict[str, int] = {}
        for c in candidates:
            norm_subj = " ".join(sorted(set(lemmatize_text(c.subject))))
            if norm_subj:
                subject_counts[norm_subj] = subject_counts.get(norm_subj, 0) + 1
        has_multi_active_same_subject = any(cnt > 1 for cnt in subject_counts.values())

        has_conflict_or_history = has_multi_active_same_subject or any(
            c.origin == FactOrigin.DISPUTE_PAIR or c.superseded_by is not None or c.assistant_caveat
            for c in candidates
        )
        status = RetrievalStatus.CONFLICT_OR_SUPERSEDED if has_conflict_or_history else RetrievalStatus.EXACT_MATCH

        # OG-RAG greedy diversity cover: when not presenting conflicting alternatives,
        # avoid burning multiple slots of the 3-5 voice budget on duplicate (subject, attribute) clones.
        if status == RetrievalStatus.EXACT_MATCH:
            deduped: list[FactRecord] = []
            seen_slot_keys: set[tuple[str, str]] = set()
            for c in candidates:
                if c.attribute:
                    slot_key = (
                        " ".join(sorted(set(lemmatize_text(c.subject)))),
                        normalize_slot_name(c.attribute),
                    )
                    if slot_key in seen_slot_keys:
                        continue
                    seen_slot_keys.add(slot_key)
                deduped.append(c)
            candidates = deduped

        return RetrievalResult(status=status, items=candidates[:eff_limit], depth=depth, elapsed_ms=elapsed)

    def list_entity_facts(
        self,
        entity_query: str,
        *,
        audience: Audience = Audience.GUEST,
    ) -> list[FactRecord]:
        """Structured lookup of active facts covering all entity lemmas (`OaK` tool helper)."""
        raw = self._search_raw_candidates(
            query=entity_query,
            audience=audience,
            include_history=False,
            include_retain_only=False,
            limit=10,
        )
        req_entities = extract_entity_lemmas(entity_query)
        if not req_entities:
            return raw
        out: list[FactRecord] = []
        for item in raw:
            subj_lemmas = set(lemmatize_text(item.subject))
            if all(e in subj_lemmas for e in req_entities):
                out.append(item)
        return out

    def retrieve_for_tool_call(
        self,
        query: str,
        *,
        audience: Audience = Audience.GUEST,
        limit: int = 5,
    ) -> list[FactRecord]:
        """Typed Memory -> Tools barrier (fail-closed default GUEST; blocks preferences & autobiography)."""
        return self._search_raw_candidates(
            query=query,
            audience=audience,
            include_history=False,
            include_retain_only=False,
            allowed_memory_types={MemoryType.PROJECT_CONSTRAINT, MemoryType.FACT},
            limit=min(limit, 5),
        )

    def is_source_up_to_date(self, file_path: str, sha256: str) -> bool:
        row = self._conn.execute(
            "SELECT sha256 FROM ingested_sources WHERE file_path = ?",
            (file_path,),
        ).fetchone()
        return row is not None and row["sha256"] == sha256

    def mark_source_ingested(self, file_path: str, sha256: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO ingested_sources (file_path, sha256, ingested_at) VALUES (?, ?, ?)",
            (file_path, sha256, _iso(_utc_now())),
        )
        self._conn.commit()

    def archive_old_routine_facts(self, *, older_than: datetime) -> int:
        """Demote aged routine ACTIVE facts to ARCHIVE, preserving ANCHOR and PROJECT_CONSTRAINT."""
        cur = self._conn.execute(
            """
            UPDATE facts
            SET shelf = ?
            WHERE shelf = ?
              AND memory_type IN (?, ?)
              AND origin != ?
              AND valid_from < ?
              AND superseded_by IS NULL
              AND quarantined_at IS NULL
            """,
            (
                MemoryShelf.ARCHIVE.value,
                MemoryShelf.ACTIVE.value,
                MemoryType.FACT.value,
                MemoryType.PROSPECTIVE.value,
                FactOrigin.CANON_DOC.value,
                _iso(older_than),
            ),
        )
        self._conn.commit()
        return int(cur.rowcount)

    def detect_oral_vs_canon_conflicts(self) -> list[dict[str, str]]:
        """Find active discrepancies where an oral decision differs from an ingested project canon fact."""
        rows = self._conn.execute(
            """
            SELECT
                o.subject AS subject,
                o.attribute AS attribute,
                o.attribute_value AS oral_value,
                c.attribute_value AS canon_value
            FROM facts o
            JOIN facts c
              ON o.subject_lemmas = c.subject_lemmas
             AND o.attribute_normalized = c.attribute_normalized
            WHERE o.origin = ?
              AND c.origin = ?
              AND o.attribute_normalized IS NOT NULL
              AND o.attribute_value IS NOT NULL
              AND c.attribute_value IS NOT NULL
              AND lower(trim(o.attribute_value)) != lower(trim(c.attribute_value))
              AND o.superseded_by IS NULL AND o.quarantined_at IS NULL
              AND c.superseded_by IS NULL AND c.quarantined_at IS NULL
            """,
            (FactOrigin.OWNER_DIRECT.value, FactOrigin.CANON_DOC.value),
        ).fetchall()
        return [dict(r) for r in rows]

    def backup_to_file(self, dest_path: str | Path) -> None:
        """Consistent online SQLite backup safe under WAL mode."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(dest)) as bkp_conn:
            self._conn.backup(bkp_conn)

    def supersede_canon_facts_for_source(self, source_file: str) -> int:
        """Close previous CANON_DOC facts extracted from `source_file` before re-ingesting updated doc."""
        now = _iso(_utc_now())
        rows = self._conn.execute(
            """
            SELECT fact_id FROM facts
            WHERE origin = ? AND source_file = ? AND superseded_by IS NULL
            """,
            (FactOrigin.CANON_DOC.value, source_file),
        ).fetchall()
        for r in rows:
            self._conn.execute("DELETE FROM facts_fts WHERE fact_id = ?", (r["fact_id"],))
        cur = self._conn.execute(
            """
            UPDATE facts SET superseded_by = 'canon_refresh', valid_until = ?
            WHERE origin = ? AND source_file = ? AND superseded_by IS NULL
            """,
            (now, FactOrigin.CANON_DOC.value, source_file),
        )
        self._conn.commit()
        return int(cur.rowcount)

    def purge_inner_circle_person(self, name: str) -> bool:
        """Cascade purge of an inner-circle person from SQLite, FTS5, and physical journal files."""
        norm = name.strip()
        ep_rows = self._conn.execute(
            "SELECT episode_id FROM episodes WHERE lower(speaker) = lower(?) AND visibility = ?",
            (norm, Audience.INNER_CIRCLE.value),
        ).fetchall()
        ep_ids = [r["episode_id"] for r in ep_rows]
        if ep_ids:
            ph = ",".join("?" for _ in ep_ids)
            fact_rows = self._conn.execute(
                f"SELECT fact_id FROM facts WHERE episode_id IN ({ph})", ep_ids
            ).fetchall()
            for fr in fact_rows:
                self._conn.execute("DELETE FROM facts_fts WHERE fact_id = ?", (fr["fact_id"],))
            self._conn.execute(f"DELETE FROM facts WHERE episode_id IN ({ph})", ep_ids)
            self._conn.execute(f"DELETE FROM episodes WHERE episode_id IN ({ph})", ep_ids)

        cur_p = self._conn.execute(
            "DELETE FROM inner_circle_people WHERE lower(name) = lower(?)", (norm,)
        )
        self.contour_version += 1
        self._conn.commit()

        files_removed = False
        if self.storage is not None:
            files_removed = self.storage.purge_inner_circle_person_files(norm)
        return bool(ep_ids or cur_p.rowcount > 0 or files_removed)

    def link_similar_names(self, person_a: str, person_b: str, note: str = "") -> None:
        """Record a non-merging SIMILAR_NAME edge (SC-22 namesake disambiguation)."""
        a, b = sorted([person_a.strip(), person_b.strip()])
        if not a or a == b:
            return
        self._conn.execute(
            "INSERT OR REPLACE INTO similar_names (person_a, person_b, note) VALUES (?, ?, ?)",
            (a, b, note.strip()),
        )
        self._conn.commit()

    def get_similar_names(self, person_id_or_name: str) -> list[dict[str, str]]:
        target = person_id_or_name.strip()
        rows = self._conn.execute(
            "SELECT person_a, person_b, note FROM similar_names WHERE person_a = ? OR person_b = ?",
            (target, target),
        ).fetchall()
        return [dict(r) for r in rows]
