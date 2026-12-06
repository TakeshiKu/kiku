"""7-zone physical storage layout for Kiku on the home server.

Zones inside root (`/data/kiku/` in production):
  1. canon/     - owner-governed persona, glossary, domain ontology packs, evals
  2. bodies/    - BodyManifest passports, calibrations, voice profile
  3. journal/   - append-only plain-text JSONL logs physically isolated by contour & person:
                  owner_personal/, owner_work/, inner_circle/<person_id>/, autobiography/, facts_log/
  4. media/     - camera frames and voice notes stored by date/hash outside text logs
  5. runtime/   - disposable rebuildable SQLite index (`index.sqlite`) + prospective timers
  6. bridge/    - one-way drafts to owner's project repos, conflict alerts, evolution proposals
  7. backups/   - consistent SQLite snapshots and cold archives
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .models import Audience

_MONTH_RE = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")


def _sign_record(payload: dict[str, Any]) -> dict[str, Any]:
    copy = {k: v for k, v in payload.items() if k != "sha256"}
    canonical = json.dumps(copy, ensure_ascii=False, sort_keys=True)
    copy["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return copy


def _verify_line(line: str, fpath: Path) -> dict[str, Any]:
    raw = json.loads(line)
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed JSONL record in {fpath}")
    stored_hash = raw.get("sha256", "")
    if not isinstance(stored_hash, str) or len(stored_hash) != 64:
        raise ValueError(f"Missing or invalid sha256 in {fpath}")
    body = {k: v for k, v in raw.items() if k != "sha256"}
    canonical = json.dumps(body, ensure_ascii=False, sort_keys=True)
    actual_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if stored_hash != actual_hash:
        raise ValueError(f"Corrupted journal entry in {fpath}: sha256 mismatch")
    body["sha256"] = actual_hash
    return body


@dataclass(frozen=True)
class JournalEntry:
    episode_id: str
    occurred_at: str
    logical_day: str
    speaker: str
    contour: str
    visibility: str
    verbatim_text: str
    sha256: str


class KikuStorageLayout:
    """Manages the 7-zone server directory tree and append-only plain-text journals."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.canon_dir = self.root / "canon"
        self.domains_dir = self.canon_dir / "domains"
        self.bodies_dir = self.root / "bodies"
        self.journal_dir = self.root / "journal"
        self.owner_personal_dir = self.journal_dir / "owner_personal"
        self.owner_work_dir = self.journal_dir / "owner_work"
        self.inner_circle_dir = self.journal_dir / "inner_circle"
        self.autobiography_dir = self.journal_dir / "autobiography"
        self.facts_log_dir = self.journal_dir / "facts_log"
        self.media_dir = self.root / "media"
        self.runtime_dir = self.root / "runtime"
        self.bridge_dir = self.root / "bridge"
        self.project_drafts_dir = self.bridge_dir / "project_drafts"
        self.conflicts_dir = self.bridge_dir / "conflicts"
        self.evolution_dir = self.bridge_dir / "evolution_proposals"
        self.backups_dir = self.root / "backups"

    def ensure_dirs(self) -> None:
        for d in (
            self.canon_dir,
            self.domains_dir,
            self.bodies_dir,
            self.owner_personal_dir,
            self.owner_work_dir,
            self.inner_circle_dir,
            self.autobiography_dir,
            self.facts_log_dir,
            self.media_dir,
            self.runtime_dir,
            self.project_drafts_dir,
            self.conflicts_dir,
            self.evolution_dir,
            self.backups_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def index_db_path(self) -> Path:
        self.ensure_dirs()
        return self.runtime_dir / "index.sqlite"

    @staticmethod
    def _safe_slug(raw: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in raw.strip().lower())
        cleaned = cleaned.strip("._")
        return cleaned or "unknown"

    @staticmethod
    def _validated_month(logical_day: str) -> str:
        candidate = logical_day[:7] if len(logical_day) >= 7 else ""
        if not _MONTH_RE.fullmatch(candidate):
            raise ValueError(f"Invalid logical_day month prefix: {logical_day!r}")
        return candidate

    def resolve_journal_file(
        self,
        *,
        contour: str,
        visibility: Audience,
        speaker: str,
        logical_day: str,
    ) -> Optional[Path]:
        """Route episode to its physically isolated monthly JSONL file (None for guests)."""
        if visibility == Audience.GUEST:
            return None
        self.ensure_dirs()
        month = self._validated_month(logical_day)
        if visibility == Audience.INNER_CIRCLE:
            person_dir = self.inner_circle_dir / self._safe_slug(speaker)
            person_dir.mkdir(parents=True, exist_ok=True)
            return person_dir / f"{month}.jsonl"
        if contour == "work":
            return self.owner_work_dir / f"{month}.jsonl"
        return self.owner_personal_dir / f"{month}.jsonl"

    def append_journal_episode(
        self,
        *,
        episode_id: str,
        occurred_at: str,
        logical_day: str,
        speaker: str,
        contour: str,
        visibility: Audience,
        verbatim_text: str,
    ) -> Optional[Path]:
        target = self.resolve_journal_file(
            contour=contour,
            visibility=visibility,
            speaker=speaker,
            logical_day=logical_day,
        )
        if target is None:
            return None
        signed = _sign_record(
            {
                "episode_id": episode_id,
                "occurred_at": occurred_at,
                "logical_day": logical_day,
                "speaker": speaker,
                "contour": contour,
                "visibility": visibility.value,
                "verbatim_text": verbatim_text,
            }
        )
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(signed, ensure_ascii=False) + "\n")
        return target

    def append_fact_event(self, payload: dict[str, Any], *, visibility: Audience, speaker: str = "owner") -> Optional[Path]:
        """Append fact creation/quarantine/restore event to plain-text log for full SQLite rebuild."""
        if visibility == Audience.GUEST:
            return None
        self.ensure_dirs()
        if visibility == Audience.INNER_CIRCLE:
            pdir = self.inner_circle_dir / self._safe_slug(speaker)
            pdir.mkdir(parents=True, exist_ok=True)
            target = pdir / "facts_events.jsonl"
        else:
            contour = str(payload.get("contour", "personal"))
            fname = "owner_work_facts.jsonl" if contour == "work" else "owner_personal_facts.jsonl"
            target = self.facts_log_dir / fname
        signed = _sign_record(payload)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(signed, ensure_ascii=False) + "\n")
        return target

    def append_autobiography_entry(self, payload: dict[str, Any]) -> Path:
        self.ensure_dirs()
        target = self.autobiography_dir / "entries.jsonl"
        signed = _sign_record(payload)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(signed, ensure_ascii=False) + "\n")
        return target

    def iter_journal_entries(self, *, include_work: bool = True) -> Iterator[JournalEntry]:
        """Stream all verified plain-text episode journal entries for index rebuilds."""
        self.ensure_dirs()
        roots = [self.owner_personal_dir, self.inner_circle_dir]
        if include_work:
            roots.append(self.owner_work_dir)
        files: list[Path] = []
        for r in roots:
            if r.exists():
                for p in sorted(r.rglob("*.jsonl")):
                    if p.name != "facts_events.jsonl":
                        files.append(p)
        for fpath in sorted(files):
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                verified = _verify_line(line.strip(), fpath)
                yield JournalEntry(**verified)

    def iter_fact_events(self, *, include_work: bool = True) -> Iterator[dict[str, Any]]:
        self.ensure_dirs()
        files: list[Path] = []
        p_main = self.facts_log_dir / "owner_personal_facts.jsonl"
        if p_main.exists():
            files.append(p_main)
        if include_work:
            p_work = self.facts_log_dir / "owner_work_facts.jsonl"
            if p_work.exists():
                files.append(p_work)
        if self.inner_circle_dir.exists():
            files.extend(sorted(self.inner_circle_dir.rglob("facts_events.jsonl")))
        for fpath in files:
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                yield _verify_line(line.strip(), fpath)

    def iter_autobiography_entries(self) -> Iterator[dict[str, Any]]:
        self.ensure_dirs()
        target = self.autobiography_dir / "entries.jsonl"
        if not target.exists():
            return
        for line in target.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            yield _verify_line(line.strip(), target)

    def purge_inner_circle_person_files(self, speaker_name: str) -> bool:
        """Physically delete a specific inner-circle person's journal directory without touching owner files."""
        target = self.inner_circle_dir / self._safe_slug(speaker_name)
        if target.exists() and target.is_dir():
            shutil.rmtree(target)
            return True
        return False

    def write_project_draft(self, project_slug: str, title: str, markdown_body: str) -> Path:
        """One-way bridge: stage a proposed edit for an owner's project without touching project Git."""
        self.ensure_dirs()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fname = f"{ts}_{self._safe_slug(project_slug)}_{self._safe_slug(title)}.md"
        out = self.project_drafts_dir / fname
        out.write_text(markdown_body, encoding="utf-8")
        return out
