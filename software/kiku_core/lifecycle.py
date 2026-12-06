"""Cold-start read-only project ingestor and non-destructive NightSleepEngine ('Пока я спал, пересобрал')."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from .memory import MemoryStore
from .models import Audience, FactOrigin, MemoryPermission, MemoryShelf, MemoryType
from .storage import KikuStorageLayout

# Matches structured canon property bullets like: `- визор Кику (форма): гнутый`
_STRUCTURED_SLOT_RE = re.compile(
    r"^[-*]\s*(?P<subject>[^():\n]{2,60})\s*\((?P<attr>[^():\n]{2,40})\)\s*:\s*(?P<val>[^\n]{1,120})$"
)


class ProjectReadOnlyIngestor:
    """Strictly read-only scanner over owner's existing project folders (`state.md`, `project.yaml`, `ADR-*.md`).

    Security & consistency invariants:
    - Rejects symlinks and any path resolving outside `project_dir`.
    - Scans ALL `ADR-*.md` files without arbitrary truncation.
    - Supersedes prior `CANON_DOC` facts from the same `file_path` when a document changes on disk.
    - Extracts structured `- <subject> (<attribute>): <value>` slots for end-to-end conflict checks.
    """

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def sync_project_dir(
        self,
        project_dir: str | Path,
        *,
        project_id: Optional[str] = None,
        contour: str = "personal",
    ) -> int:
        pdir = Path(project_dir)
        if not pdir.exists() or not pdir.is_dir() or pdir.is_symlink():
            return 0
        root_resolved = pdir.resolve()

        pid = project_id or pdir.name
        ingested_count = 0
        candidates = [pdir / "project.yaml", pdir / "state.md"]
        decisions_dir = pdir / "decisions"
        if decisions_dir.exists() and decisions_dir.is_dir() and not decisions_dir.is_symlink():
            candidates.extend(sorted(decisions_dir.glob("ADR-*.md")))

        for fpath in candidates:
            if fpath.is_symlink() or not fpath.exists() or not fpath.is_file():
                continue
            resolved = fpath.resolve()
            if not resolved.is_relative_to(root_resolved):
                continue

            raw_bytes = resolved.read_bytes()
            fhash = hashlib.sha256(raw_bytes).hexdigest()
            f_key = str(resolved)
            if self.store.is_source_up_to_date(f_key, fhash):
                continue

            text = raw_bytes.decode("utf-8", errors="ignore")
            snippet = self._extract_lead_summary(text)
            if not snippet:
                continue

            # Close stale CANON_DOC facts previously extracted from this exact file before re-indexing
            self.store.supersede_canon_facts_for_source(f_key)

            ep_id = self.store.add_episode(
                verbatim_text=f"[Документ {pid}/{fpath.name}] {snippet}",
                speaker="canon_ingestor",
                visibility=Audience.OWNER,
                contour=contour,
                mirror_to_journal=False,
            )
            is_adr = fpath.name.startswith("ADR-")
            self.store.add_fact(
                episode_id=ep_id,
                subject=f"проект {pid} {fpath.stem}",
                attribute="актуальный срез документа",
                attribute_value=fpath.name,
                claim_summary=f"[{pid}/{fpath.name}] {snippet}",
                verbatim_span=snippet,
                origin=FactOrigin.CANON_DOC,
                memory_type=MemoryType.PROJECT_CONSTRAINT if is_adr else MemoryType.FACT,
                shelf=MemoryShelf.ANCHOR if is_adr else MemoryShelf.ACTIVE,
                permission=MemoryPermission.MENTION_EXPLICITLY,
                visibility=Audience.OWNER,
                contour=contour,
                source_file=f_key,
                mirror_to_journal=False,
            )

            # Also extract structured `- subject (attribute): value` specifications inside the document
            for raw_line in text.splitlines():
                m = _STRUCTURED_SLOT_RE.match(raw_line.strip())
                if m:
                    subj = m.group("subject").strip()
                    attr = m.group("attr").strip()
                    val = m.group("val").strip()
                    self.store.add_fact(
                        episode_id=ep_id,
                        subject=subj,
                        attribute=attr,
                        attribute_value=val,
                        claim_summary=f"[{pid}/{fpath.name}] {subj} ({attr}): {val}",
                        verbatim_span=raw_line.strip(),
                        origin=FactOrigin.CANON_DOC,
                        memory_type=MemoryType.PROJECT_CONSTRAINT if is_adr else MemoryType.FACT,
                        shelf=MemoryShelf.ANCHOR if is_adr else MemoryShelf.ACTIVE,
                        permission=MemoryPermission.MENTION_EXPLICITLY,
                        visibility=Audience.OWNER,
                        contour=contour,
                        source_file=f_key,
                        mirror_to_journal=False,
                    )

            self.store.mark_source_ingested(f_key, fhash)
            ingested_count += 1

        return ingested_count

    @staticmethod
    def _extract_lead_summary(text: str, max_chars: int = 360) -> str:
        lines: list[str] = []
        for ln in text.splitlines():
            s = ln.strip()
            if not s or s.startswith("---") or s.startswith("#") or s.startswith("<!--"):
                continue
            lines.append(s)
            if sum(len(x) for x in lines) >= max_chars:
                break
        joined = " ".join(lines).strip()
        return joined[:max_chars]


@dataclass(frozen=True)
class SleepReport:
    verified_journal_entries: int
    archived_routine_facts: int
    detected_conflicts: int
    rebuilt_fts_rows: int
    backup_path: Optional[Path]

    def format_morning_note(self) -> str:
        bkp = self.backup_path.name if self.backup_path else "пропущен"
        return (
            f"Пока я спал, пересобрал индекс ({self.rebuilt_fts_rows} записей), "
            f"проверил дневник ({self.verified_journal_entries} строк), "
            f"увёл в архив старой рутины: {self.archived_routine_facts}, "
            f"расхождений с документами проектов: {self.detected_conflicts}, бэкап: {bkp}."
        )


class NightSleepEngine:
    """Non-destructive night consolidation & hygiene cycle (Prologue promise in deterministic code).

    Invariants:
    - NEVER edits, rewrites, or deletes `journal/*` or `canon/*` files (verified via SHA-256 before/after).
    - NEVER touches `ANCHOR` or `PROJECT_CONSTRAINT` facts when cooling old routine notes.
    - Writes oral-vs-canon discrepancies into `bridge/conflicts/` for owner review.
    - Takes a consistent SQLite `.backup()` snapshot into `backups/`.
    """

    def __init__(self, store: MemoryStore, storage: KikuStorageLayout) -> None:
        self.store = store
        self.storage = storage

    def _snapshot_protected_hashes(self) -> dict[Path, str]:
        snap: dict[Path, str] = {}
        for protected_root in (self.storage.journal_dir, self.storage.canon_dir):
            if protected_root.exists():
                for p in sorted(protected_root.rglob("*")):
                    if p.is_file():
                        snap[p] = hashlib.sha256(p.read_bytes()).hexdigest()
        return snap

    def run_sleep_cycle(
        self,
        *,
        now: Optional[datetime] = None,
        archive_after_days: int = 30,
    ) -> SleepReport:
        dt = now or datetime.now(timezone.utc)
        before_hashes = self._snapshot_protected_hashes()

        # 1. Verify plain-text journal integrity & backfill episodes/facts/autobiography
        verified_entries = sum(1 for _ in self.storage.iter_journal_entries(include_work=True))
        self.store.rebuild_all_from_journal(include_work=True)

        # 2. Detect discrepancies between fresh oral decisions and ingested project canon docs
        conflicts = self.store.detect_oral_vs_canon_conflicts()
        if conflicts:
            self.storage.ensure_dirs()
            stamp = dt.strftime("%Y%m%dT%H%M%SZ")
            cpath = self.storage.conflicts_dir / f"{stamp}_conflicts.md"
            lines = ["# Расхождения устных решений с документами проектов", ""]
            for c in conflicts:
                lines.append(
                    f"- **{c['subject']} ({c['attribute']})**: устно «{c['oral_value']}» "
                    f"против документа «{c['canon_value']}»"
                )
            cpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # 3. Cool aged routine facts to ARCHIVE (never touching ANCHOR or PROJECT_CONSTRAINT)
        cutoff = dt - timedelta(days=archive_after_days)
        archived = self.store.archive_old_routine_facts(older_than=cutoff)

        # 4. Rebuild FTS5 cleanly & take atomic SQLite backup
        rebuilt_rows = self.store.rebuild_fts_index()
        self.storage.ensure_dirs()
        bkp_path = self.storage.backups_dir / f"index_{dt.strftime('%Y%m%dT%H%M%SZ')}.sqlite"
        self.store.backup_to_file(bkp_path)

        after_hashes = self._snapshot_protected_hashes()
        if before_hashes != after_hashes:
            raise RuntimeError("Invariant violation: protected journal/canon files changed during NightSleepEngine!")

        return SleepReport(
            verified_journal_entries=verified_entries,
            archived_routine_facts=archived,
            detected_conflicts=len(conflicts),
            rebuilt_fts_rows=rebuilt_rows,
            backup_path=bkp_path,
        )
