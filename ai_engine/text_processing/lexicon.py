"""Dictionaries that drive pronunciation.

``PronunciationDictionary`` holds explicit "written -> spoken" entries (brands,
abbreviations, any word the user wants pronounced a specific way).

``SpellingLexicon`` solves the "ثلاثة vs تلاتة" problem: Darija has no standard
spelling, and a char-level model pronounces what it reads. Instead of asking writers
to follow rules, every word is reduced to a spelling key and rewritten to one
canonical form. The lexicon is meant to be learned from the training transcripts, so
the convention the model was trained on is the convention applied at inference.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from .chars import ARABIC_LETTER, clean_characters, fold

_ARABIC_WORD = re.compile(f"[{ARABIC_LETTER}]+")
_SIMPLE_TOKEN = re.compile(rf"^(?:[A-Za-zÀ-ÖØ-öø-ÿœŒ]+|[{ARABIC_LETTER}]+)$")
_BOUNDARY_CHARS = rf"A-Za-zÀ-ÖØ-öø-ÿœŒ0-9{ARABIC_LETTER}"


def latin_key(word: str) -> str:
    """Case- and accent-insensitive key for Latin-script words."""
    decomposed = unicodedata.normalize("NFD", word.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).replace("’", "'")


def _load_data(name: str) -> dict:
    with resources.files("ai_engine.text_processing").joinpath("data", name).open(encoding="utf-8") as fh:
        return json.load(fh)


def load_word_map(name: str) -> dict[str, str]:
    """Load one of the bundled ``word -> arabic`` maps (French or Arabizi lexicon)."""
    return {latin_key(k): v for k, v in _load_data(name).items() if not k.startswith("_")}


@dataclass(frozen=True)
class DictionaryEntry:
    written: str
    spoken: str
    category: str = "custom"


class PronunciationDictionary:
    """Explicit pronunciations, matched on whole words or whole phrases."""

    def __init__(self, entries: Iterable[DictionaryEntry] = ()) -> None:
        self._tokens: dict[str, DictionaryEntry] = {}
        self._phrases: dict[str, DictionaryEntry] = {}
        self._phrase_re: re.Pattern[str] | None = None
        for entry in entries:
            self.add(entry.written, entry.spoken, entry.category)

    @classmethod
    def default(cls) -> PronunciationDictionary:
        raw = _load_data("pronunciation_dictionary.json")
        return cls(DictionaryEntry(**e) for e in raw["entries"])

    @classmethod
    def from_file(cls, path: str | Path) -> PronunciationDictionary:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(DictionaryEntry(**e) for e in raw["entries"])

    def save(self, path: str | Path) -> None:
        payload = {"entries": [e.__dict__ for e in self.entries()]}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, written: str, spoken: str, category: str = "custom") -> None:
        written, spoken = written.strip(), spoken.strip()
        if not written or not spoken:
            raise ValueError("both the written and the spoken form are required")
        entry = DictionaryEntry(written, spoken, category)
        if _SIMPLE_TOKEN.match(written):
            self._tokens[latin_key(written)] = entry
        else:
            self._phrases[latin_key(written)] = entry
            self._phrase_re = None

    def remove(self, written: str) -> bool:
        key = latin_key(written.strip())
        removed = self._tokens.pop(key, None) or self._phrases.pop(key, None)
        self._phrase_re = None
        return removed is not None

    def update(self, other: PronunciationDictionary) -> None:
        """Overlay another dictionary; its entries win on conflict."""
        for entry in other.entries():
            self.add(entry.written, entry.spoken, entry.category)

    def entries(self) -> list[DictionaryEntry]:
        return [*self._tokens.values(), *self._phrases.values()]

    def lookup(self, token: str) -> DictionaryEntry | None:
        return self._tokens.get(latin_key(token))

    def phrase_pattern(self) -> re.Pattern[str] | None:
        """Regex matching every multi-word or symbol entry, longest first."""
        if not self._phrases:
            return None
        if self._phrase_re is None:
            alternatives = sorted((e.written for e in self._phrases.values()), key=len, reverse=True)
            body = "|".join(re.escape(a) for a in alternatives)
            self._phrase_re = re.compile(
                rf"(?<![{_BOUNDARY_CHARS}])(?:{body})(?![{_BOUNDARY_CHARS}])", re.IGNORECASE
            )
        return self._phrase_re

    def lookup_phrase(self, text: str) -> DictionaryEntry | None:
        return self._phrases.get(latin_key(text))


@dataclass
class LexiconReport:
    """What ``SpellingLexicon.from_corpus`` decided, for human review."""

    canonical_count: int = 0
    # key -> [(spelling, count), ...] for groups where no spelling clearly dominates.
    conflicts: dict[str, list[tuple[str, int]]] = field(default_factory=dict)


class SpellingLexicon:
    """Maps any spelling variant of a known word to its canonical spelling."""

    def __init__(self, canonical_words: Iterable[str] = ()) -> None:
        self._by_key: dict[str, str] = {}
        self._canonical: set[str] = set()
        for word in canonical_words:
            self.add(word)

    @classmethod
    def default(cls) -> SpellingLexicon:
        from .numbers import spelling_sensitive_words

        return cls([*_load_data("spelling_seed.json")["words"], *spelling_sensitive_words()])

    @classmethod
    def from_file(cls, path: str | Path) -> SpellingLexicon:
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["words"])

    @classmethod
    def from_corpus(
        cls, texts: Iterable[str], *, min_count: int = 2, min_share: float = 0.6
    ) -> tuple[SpellingLexicon, LexiconReport]:
        """Learn the canonical spelling of each word from transcripts.

        Words are grouped by spelling key and the most frequent spelling wins. A group
        is only accepted when the winner was seen ``min_count`` times and accounts for
        ``min_share`` of the group; the rest is reported as conflicts for a reviewer.
        """
        groups: dict[str, Counter[str]] = defaultdict(Counter)
        for text in texts:
            for word in _ARABIC_WORD.findall(clean_characters(text)):
                groups[fold(word)][word] += 1
        lexicon, report = cls(), LexiconReport()
        for key, counter in groups.items():
            (winner, count), total = counter.most_common(1)[0], sum(counter.values())
            if count >= min_count and count / total >= min_share:
                lexicon.add(winner)
            elif len(counter) > 1:
                report.conflicts[key] = counter.most_common()
        report.canonical_count = len(lexicon)
        return lexicon, report

    def save(self, path: str | Path) -> None:
        payload = {"words": sorted(self._canonical)}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, word: str) -> None:
        self._by_key[fold(word)] = word
        self._canonical.add(word)

    def __len__(self) -> int:
        return len(self._canonical)

    def canonical(self, word: str) -> str | None:
        """Return the canonical spelling, or ``None`` when ``word`` should stay as written."""
        if word in self._canonical:
            return None
        return self._by_key.get(fold(word))
