"""Algerian Text Processing Engine: turns free writing into text the voice can read.

The writer types however they like (Arabic script, Arabizi, French words, digits,
prices). The normalizer returns one pronounceable Arabic-script string, plus the list
of every change it made, so nothing is altered behind the writer's back and guesses
can be reviewed.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from .chars import ARABIC_LETTER, clean_characters, tidy_spacing
from .dialects import DialectProfile, get_profile
from .latin import (
    Language,
    arabizi_to_arabic,
    attach_elision,
    french_to_arabic,
    guess_language,
    spell_acronym,
)
from .lexicon import PronunciationDictionary, SpellingLexicon, latin_key, load_word_map
from .numbers import (
    MAX_NUMBER,
    PriceStyle,
    decimal_to_words,
    digits_to_words,
    number_to_words,
    phone_to_words,
    price_to_words,
)

Confidence = Literal["high", "low"]

_LATIN = "A-Za-zÀ-ÖØ-öø-ÿœŒ"
_NOT_WORD_BEFORE = rf"(?<![{_LATIN}{ARABIC_LETTER}\d])"
_NOT_WORD_AFTER = rf"(?![{_LATIN}{ARABIC_LETTER}\d])"
_GROUPED = r"\d{1,3}(?:[.,]\d{3})+"

_PHONE = re.compile(rf"{_NOT_WORD_BEFORE}0\d(?:[ .\-]?\d){{7,8}}{_NOT_WORD_AFTER}")
_PRICE = re.compile(
    rf"{_NOT_WORD_BEFORE}(\d{{1,3}}(?:[ .,]\d{{3}})+|\d+)\s*(?:دج|د\.ج\.?|DZD|DA){_NOT_WORD_AFTER}",
    re.IGNORECASE,
)
_PERCENT = re.compile(rf"{_NOT_WORD_BEFORE}(-\s?)?(\d+)(?:[.,](\d+))?\s*%")
_UNITS = {
    "kg": "كيلو", "كلغ": "كيلو", "كغ": "كيلو", "km": "كيلومتر", "كلم": "كيلومتر", "cm": "سنتيمتر",
    "سم": "سنتيمتر", "mm": "ميليمتر", "ml": "ميليلتر", "مل": "ميليلتر", "go": "جيڨا", "gb": "جيڨا",
    "mo": "ميڨا", "mb": "ميڨا", "g": "غرام", "m": "متر", "l": "لتر",
}  # fmt: skip
_UNIT = re.compile(
    rf"{_NOT_WORD_BEFORE}(\d+)(?:[.,](\d+))?"
    rf"(?:\s?(kg|km|cm|mm|ml|go|gb|mo|mb|كلغ|كغ|كلم|سم|مل)|(g|m|l)){_NOT_WORD_AFTER}",
    re.IGNORECASE,
)
_NUMBER = re.compile(rf"{_NOT_WORD_BEFORE}(?:({_GROUPED})|(\d+)[.,](\d+)|(\d+))(?![{_LATIN}\d]|[.,]\d)")
_LATIN_TOKEN = re.compile(rf"\d*[{_LATIN}][{_LATIN}\d'\-]*")
_ARABIC_TOKEN = re.compile(f"[{ARABIC_LETTER}]+")
_ELISION = re.compile(r"^([ldjnmst])'(.+)$")
_LEFTOVER = re.compile(rf"[{_LATIN}\d]+")

# Protected spans are swapped for private-use characters so later steps skip them.
_PUA_START = 0xE000


class NormalizerConfig(BaseModel):
    dialect: str = "alg_standard"
    price_style: PriceStyle = "dinar"
    # "keep" leaves Latin words untouched, to compare both strategies on a model.
    latin_strategy: Literal["transliterate", "keep"] = "transliterate"
    latin_default: Language = "french"
    remove_diacritics: bool = True


class Change(BaseModel):
    kind: str
    original: str
    replacement: str
    confidence: Confidence = "high"


class NormalizationResult(BaseModel):
    original: str
    text: str
    changes: list[Change] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def needs_review(self) -> list[Change]:
        """Changes that were guessed by rules and should be confirmed by a human."""
        return [c for c in self.changes if c.confidence == "low"]


class AlgerianTextNormalizer:
    def __init__(
        self,
        config: NormalizerConfig | None = None,
        *,
        dictionary: PronunciationDictionary | None = None,
        spelling: SpellingLexicon | None = None,
    ) -> None:
        self.config = config or NormalizerConfig()
        self.dictionary = dictionary or PronunciationDictionary.default()
        self.spelling = spelling or SpellingLexicon.default()
        self.profile: DialectProfile = get_profile(self.config.dialect)
        self._french = load_word_map("french_lexicon.json")
        self._arabizi = load_word_map("arabizi_lexicon.json")

    # ------------------------------------------------------------------ public API

    def normalize(self, text: str) -> NormalizationResult:
        changes: list[Change] = []
        protected: list[str] = []

        def protect(spoken: str) -> str:
            protected.append(spoken)
            return chr(_PUA_START + len(protected) - 1)

        def record(kind: str, original: str, replacement: str, confidence: Confidence = "high") -> str:
            if original != replacement:
                changes.append(
                    Change(kind=kind, original=original, replacement=replacement, confidence=confidence)
                )
            return replacement

        out = clean_characters(text, remove_diacritics=self.config.remove_diacritics)
        out = self._apply_phrases(out, protect, record)
        out = self._apply_numbers(out, record)
        out = self._apply_latin(out, protect, record)
        out = self._apply_arabic(out, record)
        out = "".join(
            protected[ord(ch) - _PUA_START] if _PUA_START <= ord(ch) < _PUA_START + len(protected) else ch
            for ch in out
        )
        out = tidy_spacing(out)

        warnings = []
        if self.config.latin_strategy == "transliterate":
            leftovers = sorted(set(_LEFTOVER.findall(out)))
            if leftovers:
                warnings.append(f"not converted to Arabic script: {', '.join(leftovers)}")
        if self.profile.provisional:
            warnings.append(
                f"dialect profile '{self.profile.id}' has no rules yet; text left in standard form"
            )
        return NormalizationResult(original=text, text=out, changes=changes, warnings=warnings)

    # ------------------------------------------------------------------ pipeline steps

    def _apply_phrases(self, text: str, protect: Callable[[str], str], record: Callable[..., str]) -> str:
        pattern = self.dictionary.phrase_pattern()
        if pattern is None:
            return text

        def repl(match: re.Match[str]) -> str:
            entry = self.dictionary.lookup_phrase(match.group(0))
            if entry is None:
                return match.group(0)
            return protect(record(entry.category, match.group(0), entry.spoken))

        return pattern.sub(repl, text)

    def _apply_numbers(self, text: str, record: Callable[..., str]) -> str:
        def integer(raw: str) -> int:
            return int(re.sub(r"[ .,]", "", raw))

        def say_integer(raw: str) -> str:
            digits = re.sub(r"[ .,]", "", raw)
            if (len(digits) > 1 and digits.startswith("0")) or int(digits) > MAX_NUMBER:
                return digits_to_words(digits)
            return number_to_words(int(digits))

        def say_decimal(whole: str, fraction: str | None) -> str:
            return decimal_to_words(int(whole), fraction) if fraction else say_integer(whole)

        def phone(m: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", m.group(0))
            return record("phone", m.group(0), phone_to_words(digits))

        def price(m: re.Match[str]) -> str:
            return record("price", m.group(0), price_to_words(integer(m.group(1)), self.config.price_style))

        def percent(m: re.Match[str]) -> str:
            sign = "ناقص " if m.group(1) else ""
            return record("percent", m.group(0), f"{sign}{say_decimal(m.group(2), m.group(3))} بالمية")

        def unit(m: re.Match[str]) -> str:
            name = _UNITS[(m.group(3) or m.group(4)).casefold()]
            return record("unit", m.group(0), f"{say_decimal(m.group(1), m.group(2))} {name}")

        def number(m: re.Match[str]) -> str:
            grouped, whole, fraction, plain = m.groups()
            if grouped:
                spoken = say_integer(grouped)
            elif whole:
                spoken = decimal_to_words(int(whole), fraction)
            else:
                spoken = say_integer(plain)
            return record("number", m.group(0), spoken)

        text = _PHONE.sub(phone, text)
        text = _PRICE.sub(price, text)
        text = _PERCENT.sub(percent, text)
        text = _UNIT.sub(unit, text)
        return _NUMBER.sub(number, text)

    def _apply_latin(self, text: str, protect: Callable[[str], str], record: Callable[..., str]) -> str:
        matches = list(_LATIN_TOKEN.finditer(text))
        if not matches:
            return text
        # First pass: which language is each token? Words found in both lexicons
        # ("la", "ki", "win") or with no telling spelling take the language of their
        # nearest unambiguous neighbour.
        languages: list[Language | None] = [self._language_of(m.group(0)) for m in matches]
        resolved: list[Language] = []
        for i, lang in enumerate(languages):
            if lang is None:
                near = sorted((abs(i - j), other) for j, other in enumerate(languages) if other is not None)
                lang = near[0][1] if near else self.config.latin_default
            resolved.append(lang)

        pieces, last = [], 0
        for match, lang in zip(matches, resolved):
            raw = match.group(0)
            token = raw.rstrip("'-")
            pieces.append(text[last : match.start()])
            pieces.append(self._convert_latin(token, lang, protect, record) + raw[len(token) :])
            last = match.end()
        pieces.append(text[last:])
        return "".join(pieces)

    def _language_of(self, token: str) -> Language | None:
        key = latin_key(token.rstrip("'-"))
        in_french, in_arabizi = key in self._french, key in self._arabizi
        if in_french and in_arabizi:
            return None
        if in_french:
            return "french"
        if in_arabizi:
            return "arabizi"
        return guess_language(key)

    def _convert_latin(
        self, token: str, lang: Language, protect: Callable[[str], str], record: Callable[..., str]
    ) -> str:
        entry = self.dictionary.lookup(token)
        if entry is not None:
            return protect(record(entry.category, token, entry.spoken))
        if self.config.latin_strategy == "keep":
            return token
        if "-" in token:
            parts = [p for p in token.split("-") if p]
            return " ".join(self._convert_latin(p, lang, protect, record) for p in parts)

        key = latin_key(token)
        has_digit = any(ch.isdigit() for ch in token)
        letters = sum(ch.isalpha() for ch in token)
        if has_digit and not (token.islower() and letters >= 2):
            # Model codes such as "A5": read letters and numbers separately.
            parts = re.findall(r"\d+|\D+", token)
            spoken = " ".join(number_to_words(int(p)) if p.isdigit() else spell_acronym(p) for p in parts)
            return protect(record("code", token, spoken, "low"))
        if key in self._arabizi and (lang == "arabizi" or key not in self._french):
            return record("arabizi", token, self._arabizi[key])
        if key in self._french:
            return protect(record("french", token, self._french[key]))
        if has_digit or lang == "arabizi":
            return record("arabizi", token, arabizi_to_arabic(token), "low")
        if token.isupper() and len(token) <= 5:
            return protect(record("acronym", token, spell_acronym(token), "low"))

        elision = _ELISION.match(key)
        if elision and elision.group(2) in self._french:
            spoken = attach_elision(elision.group(1), self._french[elision.group(2)])
            return protect(record("french", token, spoken))
        return protect(record("french", token, french_to_arabic(token), "low"))

    def _apply_arabic(self, text: str, record: Callable[..., str]) -> str:
        def repl(match: re.Match[str]) -> str:
            word = match.group(0)
            canonical = self.spelling.canonical(word)
            if canonical is not None:
                word = record("spelling", match.group(0), canonical)
            rendered = self.profile.render(word)
            if rendered != word:
                record("dialect", word, rendered)
            return rendered

        return _ARABIC_TOKEN.sub(repl, text)
