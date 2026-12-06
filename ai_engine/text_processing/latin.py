"""Latin-script words inside Algerian text: French, Arabizi and acronyms.

The base model was never trained on French, so by default Latin words are rewritten
in Arabic letters the way Algerians pronounce them. Lexicon hits are reliable; the
rule-based fallbacks are approximations and are reported as low confidence so a
human can confirm them or add a dictionary entry.
"""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["french", "arabizi"]

_VOWELS = "aeiouyàâéèêëîïôöùûüœ"
_ARABIZI_DIGITS = "23579"

# French letter names, used to spell acronyms ("SMS" -> "إس إم إس").
_LETTER_NAMES = {
    "a": "آ", "b": "بي", "c": "سي", "d": "دي", "e": "أو", "f": "إف", "g": "جي", "h": "آش", "i": "إي",
    "j": "جي", "k": "كا", "l": "إل", "m": "إم", "n": "إن", "o": "أو", "p": "بي", "q": "كي", "r": "إر",
    "s": "إس", "t": "تي", "u": "إي", "v": "في", "w": "دوبل في", "x": "إكس", "y": "إيڨريك", "z": "زاد",
}  # fmt: skip

_FRENCH_CUES = re.compile(r"[àâéèêëîïôöùûüœç]|tion|eau|eux|ment$|eur$|aire$|ique$|ette$|qu|oi|ph|x$")
_ARABIZI_CUES = re.compile(r"[23579]|kh|gh|dj|^el|^l[bcdfgjkmnqrstz]|ch$|a$")

# Ordered French rules: (pattern matched at the current position, replacement).
_FRENCH_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(p), r)
    for p, r in [
        (r"eaux?", "و"),
        (r"tion", "سيون"),
        (r"tch", "تش"),
        (r"ch", "ش"),
        (r"ph", "ف"),
        (r"gn", "ني"),
        (r"qu", "ك"),
        (r"gu(?=[eiyéèê])", "ڨ"),
        (r"ou", "و"),
        (r"oi", "وا"),
        (r"au", "و"),
        (r"(?:ain|ein|in|im|un)(?![aeiouyéèêàâîôûnm])", "ان"),
        (r"(?:an|am|en|em|on|om)(?![aeiouyéèêàâîôûnm])", "ون"),
        (r"ai|ei", "ي"),
        (r"eu|œu|œ", "و"),
        (r"c(?=[eiyéèê])|ç|ss", "س"),
        (r"(?<=[aeiouyéèêàâîôû])s(?=[aeiouyéèêàâîôû])", "ز"),
        (r"g(?=[eiyéèê])|j", "ج"),
        (r"th", "ت"),
        (r"[ckq]", "ك"),
        (r"x", "كس"),
        (r"g", "ڨ"),
        (r"[pb]", "ب"),
        (r"[vf]", "ف"),
        (r"[aàâ]", "ا"),
        (r"[iîïyéèêë]", "ي"),
        (r"[oôöuùûü]", "و"),
        (r"h", ""),
        (r"w", "و"),
        (r"z", "ز"),
        (r"d", "د"),
        (r"l", "ل"),
        (r"m", "م"),
        (r"n", "ن"),
        (r"r", "ر"),
        (r"s", "س"),
        (r"t", "ت"),
    ]
]

_ARABIZI_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(p), r)
    for p, r in [
        (r"tch", "تش"),
        (r"ch|sh", "ش"),
        (r"kh|5", "خ"),
        (r"gh", "غ"),
        (r"dj", "ج"),
        (r"th", "ث"),
        (r"dh", "ذ"),
        (r"ou|oo", "و"),
        (r"ee", "ي"),
        (r"3", "ع"),
        (r"7", "ح"),
        (r"9|q", "ق"),
        (r"2", "ء"),
        (r"a", "ا"),
        (r"[iy]", "ي"),
        (r"[ou]", "و"),
        (r"e", ""),
        (r"[bp]", "ب"),
        (r"[fv]", "ف"),
        (r"g", "ڨ"),
        (r"[ck]", "ك"),
        (r"x", "كس"),
        (r"h", "ه"),
        (r"j", "ج"),
        (r"w", "و"),
        (r"z", "ز"),
        (r"d", "د"),
        (r"l", "ل"),
        (r"m", "م"),
        (r"n", "ن"),
        (r"r", "ر"),
        (r"s", "س"),
        (r"t", "ت"),
    ]
]


def _scan(word: str, rules: list[tuple[re.Pattern[str], str]]) -> str:
    out, pos = [], 0
    while pos < len(word):
        for pattern, replacement in rules:
            match = pattern.match(word, pos)
            if match:
                out.append(replacement)
                pos = match.end()
                break
        else:
            pos += 1  # apostrophes, hyphens and anything unknown are dropped
    return "".join(out)


def _collapse_doubles(word: str) -> str:
    return re.sub(r"([bdfglmnprt])\1", r"\1", word)


def _initial_vowel(word: str, arabic: str) -> str:
    """Arabic words cannot start on a bare vowel letter; give them a hamza seat."""
    if not word or not arabic:
        return arabic
    first = word[0]
    if first in "aàâ":
        return "أ" + arabic[1:]
    if first in "iîeéèê":
        return "إ" + (arabic.removeprefix("ي"))
    if first in "oôuù":
        return "أ" + arabic
    return arabic


def french_to_arabic(word: str) -> str:
    """Approximate Algerian pronunciation of a French word, in Arabic letters."""
    w = word.casefold().replace("’", "'")
    elision = re.match(r"([ldjnmst])'(?=.)", w)
    if elision:
        return attach_elision(elision.group(1), french_to_arabic(w[elision.end() :]))
    w = _collapse_doubles(w)
    # Silent endings. A final "e" is silent but keeps the consonant before it sounded
    # ("commande"), whereas a bare final consonant is itself silent ("gratuit").
    w = re.sub(r"(?<=.)(?:er|ez)$", "é", w)
    silent_e = re.search(r"(?<=[a-zàâéèêîôûç]{2})es?$", w) if len(w) > 3 else None
    if silent_e:
        w = re.sub(r"c$", "ç", re.sub(r"g$", "j", w[: silent_e.start()]))
    else:
        w = re.sub(r"(?<=[aeiouyéèêàâîôûnr])(?:ts|ds|[stdxp])$", "", w)
    # A pronounced "e" (closed syllable) versus a dropped schwa.
    chars = list(w)
    for i, ch in enumerate(chars):
        if ch != "e":
            continue
        nxt, after = "".join(chars[i + 1 : i + 2]), "".join(chars[i + 2 : i + 3])
        digraph = ch + nxt in {"ea", "ei", "eu", "en", "em"}
        closed = nxt and nxt not in _VOWELS and (not after or after not in _VOWELS)
        if not digraph and closed:
            chars[i] = "è"
    return _initial_vowel(w, _scan("".join(chars), _FRENCH_RULES))


def attach_elision(letter: str, stem: str) -> str:
    """Glue an elided article onto a word: l' + "أوفر" -> "لوفر", l' + "أجونس" -> "لاجونس"."""
    if stem[:1] in "أإ":
        stem = stem[1:] if stem[1:2] in "وي" else "ا" + stem[1:]
    return _scan(letter, _FRENCH_RULES) + stem


def arabizi_to_arabic(word: str) -> str:
    """Approximate Arabic spelling of an Arabizi word.

    Short vowels are ambiguous in Arabizi, so this is a best guess; frequent words
    belong in the Arabizi lexicon.
    """
    w = word.casefold().replace("’", "'")
    prefix = ""
    article = re.match(r"(?:el[-' ]?|l')(?=.{2,})", w)
    if article:
        prefix, w = "ال", w[article.end() :]
    return prefix + _initial_vowel(w, _scan(w, _ARABIZI_RULES))


def spell_acronym(word: str) -> str:
    return " ".join(_LETTER_NAMES[ch] for ch in word.casefold() if ch in _LETTER_NAMES)


def guess_language(word: str) -> Language | None:
    """Guess whether an unknown Latin word is French or Arabizi.

    Returns ``None`` when the spelling gives no clue; the caller then decides from
    the surrounding words.
    """
    w = word.casefold()
    if any(d in w for d in _ARABIZI_DIGITS):
        return "arabizi"
    french = len(_FRENCH_CUES.findall(w))
    arabizi = len(_ARABIZI_CUES.findall(w))
    if french == arabizi:
        return None
    return "french" if french > arabizi else "arabizi"
