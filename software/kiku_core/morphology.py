from __future__ import annotations

import re
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Optional

try:
    import pymorphy3  # type: ignore

    _MORPH: Optional["pymorphy3.MorphAnalyzer"] = pymorphy3.MorphAnalyzer()
except Exception:
    _MORPH = None

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*|[А-Яа-яЁё0-9]+", re.UNICODE)
_CODE_RE = re.compile(
    r"\b(?:[A-Za-z]{2,}[-_]?[0-9]{1,}[A-Za-z0-9-]*|[A-Za-z][0-9]{1,4}|[0-9]{1,4}[A-Za-z]{1,4})\b"
)

_STOP_WORDS = frozenset(
    {
        "а", "без", "более", "будет", "бы", "был", "была", "были", "было", "быть",
        "в", "вам", "вас", "весь", "во", "вот", "все", "всё", "вы", "где", "да",
        "давай", "даже", "для", "до", "его", "ее", "её", "если", "есть", "еще", "ещё",
        "же", "за", "здесь", "и", "из", "или", "им", "их", "к", "как", "какая",
        "какие", "какой", "какое", "кику", "когда", "кто", "ли", "лишь", "мне", "мной",
        "мог", "могу", "может", "можно", "мой", "моя", "мы", "на", "надо", "нам",
        "нас", "наш", "не", "него", "нее", "нет", "ни", "них", "но", "ну", "о", "об",
        "один", "он", "она", "они", "оно", "от", "очень", "по", "под", "пока",
        "почему", "при", "про", "просто", "раз", "с", "сам", "себе", "себя",
        "сейчас", "сказать", "сколько", "со", "так", "там", "тебе", "тебя", "тем",
        "теперь", "то", "тобой", "того", "тоже", "только", "том", "тот", "ту",
        "тут", "ты", "у", "уже", "хоть", "хотя", "чего", "чем", "через", "что",
        "чтобы", "эта", "эти", "это", "этого", "этой", "этом", "этот", "я",
        # Common question/action filler verbs/adjectives that are not entity subjects
        "делать", "сделать", "утвердить", "заложить", "поругать", "честно",
        "идея", "отказаться", "решить", "забыть", "помнить", "рассказать",
        "дело", "вопрос", "запись", "каким", "какую", "каком", "нужный",
    }
)

# Generic measurement/attribute words that can match across DIFFERENT physical entities
# (e.g., "зазор" matches both "обойма привода" and "верхняя крышка").
GENERIC_ATTRIBUTE_LEMMAS = frozenset(
    {
        "зазор", "размер", "длина", "ширина", "высота", "толщина", "вес", "масса",
        "цена", "бюджет", "срок", "дата", "версия", "напряжение", "ток", "мощность",
        "параметр", "статус", "план", "идея", "вариант", "решение", "настройка",
        "материал", "цвет", "форма", "питание", "пин", "порт", "угол", "скорость",
    }
)


def compute_logical_day(dt: datetime, boundary_hour: int = 5) -> str:
    """Compute logical day string (YYYY-MM-DD) with day rollover at 05:00 (SC-27)."""
    shifted = dt - timedelta(hours=boundary_hour)
    return shifted.strftime("%Y-%m-%d")


@lru_cache(maxsize=4096)
def _lemmatize_word(word: str) -> tuple[str, str]:
    """Return (lemma, pos_tag) for a lowercase word."""
    w = word.lower().replace("ё", "е")
    if _MORPH is not None and re.fullmatch(r"[а-я]+", w):
        parsed = _MORPH.parse(w)
        if parsed:
            top = parsed[0]
            lemma = top.normal_form.replace("ё", "е")
            pos = str(top.tag.POS or "")
            return lemma, pos
    return w, "UNKN"


def extract_codes(text: str) -> list[str]:
    """Extract exact alphanumeric technical codes like ADR-0032, STS3215."""
    return [m.group(0).upper() for m in _CODE_RE.finditer(text)]


def lemmatize_text(text: str, drop_stopwords: bool = True) -> list[str]:
    """Tokenize and lemmatize Russian/English text while keeping exact codes."""
    result: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower().replace("ё", "е")
        if _CODE_RE.fullmatch(raw):
            result.append(low)
            continue
        lemma, _ = _lemmatize_word(low)
        if drop_stopwords and (lemma in _STOP_WORDS or low in _STOP_WORDS or len(lemma) < 2):
            continue
        result.append(lemma)
    return result


def extract_entity_lemmas(text: str) -> list[str]:
    """Extract content-bearing entity lemmas (preferring nouns & codes, excluding generic attributes)."""
    entities: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower().replace("ё", "е")
        if _CODE_RE.fullmatch(raw):
            if low not in seen:
                entities.append(low)
                seen.add(low)
            continue
        lemma, pos = _lemmatize_word(low)
        if lemma in _STOP_WORDS or low in _STOP_WORDS or len(lemma) < 3:
            continue
        if lemma in GENERIC_ATTRIBUTE_LEMMAS:
            continue
        # Keep nouns, unknown/foreign tokens (like CPU, RAG), and adjectives only if no noun fallback
        if pos in {"NOUN", "UNKN", ""}:
            if lemma not in seen:
                entities.append(lemma)
                seen.add(lemma)
    return entities
