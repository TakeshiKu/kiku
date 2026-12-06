"""Two-tier thin operational ontology for Kiku (Upper Kernel + pluggable Domain Attribute Rules).

Implements verified 2024-2026 ontology patterns without RDF/OWL bloat:
1. Pluggable domain attribute rules (`single_valued` functional slots + `invalidates_attributes`
   against STALE implicit conflicts in <0.5 ms with zero LLM calls).
2. Typed deterministic ontology query functions (`OaK` / `EvoOntology` pattern) so compact/fast
   models inspect structured entity cards instead of guessing over raw text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .models import Audience, FactRecord, MemoryType
from .morphology import lemmatize_text

if TYPE_CHECKING:
    from .memory import MemoryStore


class UpperEntityKind(str, Enum):
    """Frozen Upper Kernel: 6 core entity types of Kiku's thin operational ontology."""

    CONTOUR = "contour"
    PROJECT = "project"
    PERSON = "person"
    BODY_SHELL = "body_shell"
    EPISODE = "episode"
    FACT_CARD = "fact_card"


class UpperLinkKind(str, Enum):
    """Frozen Upper Kernel: 4 core typed link kinds (including SIMILAR_NAME against SC-22 merges)."""

    DERIVED_FROM = "derived_from"
    SUPERSEDES = "supersedes"
    DISPUTES_WITH = "disputes_with"
    SIMILAR_NAME = "similar_name"


@dataclass(frozen=True)
class OntologyLink:
    source_id: str
    link_kind: UpperLinkKind
    target_id: str
    note: str = ""


def normalize_slot_name(name: str) -> str:
    tokens = lemmatize_text(name, drop_stopwords=False)
    return "_".join(tokens) if tokens else name.strip().lower()


@dataclass(frozen=True)
class AttributeRule:
    """Declarative rule for a domain attribute slot."""

    attribute: str
    single_valued: bool = True
    invalidates_attributes: tuple[str, ...] = field(default_factory=tuple)
    allowed_units: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""

    @property
    def normalized_name(self) -> str:
        return normalize_slot_name(self.attribute)

    @property
    def normalized_invalidates(self) -> tuple[str, ...]:
        return tuple(normalize_slot_name(a) for a in self.invalidates_attributes)


class OntologyRegistry:
    """Extensible registry of domain attribute rules (loadable from code or JSON/YAML-like dicts)."""

    def __init__(self, rules: Optional[list[AttributeRule]] = None) -> None:
        self._rules: dict[str, AttributeRule] = {}
        for r in rules or []:
            self.register(r)

    def register(self, rule: AttributeRule) -> None:
        self._rules[rule.normalized_name] = rule

    def get_rule(self, attribute: Optional[str]) -> Optional[AttributeRule]:
        if not attribute:
            return None
        return self._rules.get(normalize_slot_name(attribute))

    def load_domain_pack_json(self, path: str | Path) -> int:
        """Load pluggable domain attribute rules from a JSON pack without touching core code."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        count = 0
        for item in data.get("attributes", []):
            self.register(
                AttributeRule(
                    attribute=item["attribute"],
                    single_valued=bool(item.get("single_valued", True)),
                    invalidates_attributes=tuple(item.get("invalidates_attributes", ())),
                    allowed_units=tuple(item.get("allowed_units", ())),
                    description=str(item.get("description", "")),
                )
            )
            count += 1
        return count

    def export_rules(self) -> list[dict[str, object]]:
        return [
            {
                "attribute": r.attribute,
                "normalized": r.normalized_name,
                "single_valued": r.single_valued,
                "invalidates_attributes": list(r.invalidates_attributes),
                "allowed_units": list(r.allowed_units),
                "description": r.description,
            }
            for r in self._rules.values()
        ]


def default_kiku_ontology() -> OntologyRegistry:
    """Default pluggable rules for DIY engineering + everyday life state transitions."""
    return OntologyRegistry(
        rules=[
            AttributeRule("форма", single_valued=True, description="Геометрическая форма детали/узла"),
            AttributeRule("материал", single_valued=True, description="Основной материал узла"),
            AttributeRule("зазор", single_valued=True, allowed_units=("мм", "mm")),
            AttributeRule("напряжение", single_valued=True, allowed_units=("В", "V")),
            AttributeRule(
                "город проживания",
                single_valued=True,
                invalidates_attributes=("спортзал", "маршрут до офиса", "район доставки"),
                description="Переезд автоматически помечает старые локальные привязки устаревшими (STALE)",
            ),
            AttributeRule("рабочий режим дня", single_valued=False, description="Может зависеть от будней/выходных"),
        ]
    )


class OntologyQueryTools:
    """Typed deterministic ontology operations (`OaK` / `EvoOntology` active tool layer)."""

    def __init__(self, store: "MemoryStore") -> None:
        self.store = store

    def get_entity_card(
        self,
        entity_query: str,
        *,
        audience: Audience = Audience.GUEST,
    ) -> dict[str, object]:
        """Return a structured card of all active attributes & constraints for a target entity."""
        facts = self.store.list_entity_facts(entity_query, audience=audience)
        slots: dict[str, str] = {}
        constraints: list[str] = []
        disputes: list[dict[str, str]] = []
        for f in facts:
            if f.attribute and f.attribute_value:
                slots[f.attribute] = f.attribute_value
            if f.memory_type == MemoryType.PROJECT_CONSTRAINT:
                constraints.append(f.claim_summary)
            if f.assistant_caveat:
                disputes.append({"claim": f.verbatim_span, "caveat": f.assistant_caveat})
        return {
            "entity_query": entity_query,
            "found": len(facts) > 0,
            "fact_count": len(facts),
            "slots": slots,
            "constraints": constraints,
            "disputes": disputes,
        }

    def list_active_decisions(
        self,
        *,
        audience: Audience = Audience.GUEST,
        limit: int = 10,
    ) -> list[dict[str, str]]:
        """List active engineering constraints and decisions (fail-closed by audience)."""
        rows = self.store.export_readable_summary(audience=audience)
        out = [
            r
            for r in rows
            if r["memory_type"] in {MemoryType.PROJECT_CONSTRAINT.value, MemoryType.FACT.value}
        ]
        return out[:limit]
