"""Character-level cleanup for Algerian text.

Everything here is lossless with respect to meaning: it only removes or unifies
characters that carry no information for a char-level TTS model, or that the model
vocabulary does not contain at all.
"""

from __future__ import annotations

import re
import unicodedata

ARABIC_LETTER = r"\u0621-\u063A\u0641-\u064A\u066E-\u06D3"
ARABIC_DIACRITICS = r"\u064B-\u0652\u0670\u0653-\u065F"

_ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_TATWEEL = re.compile("\u0640")
_DIACRITICS = re.compile(f"[{ARABIC_DIACRITICS}]")
_ELONGATION = re.compile(r"(.)\1{2,}")
_SPACES = re.compile(r"[ \t\u00a0]+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([،؛؟.,;:!?…])")
_PUNCT_NO_SPACE = re.compile(r"([،؛؟!?…])(?=[^\s،؛؟.,;:!?…\d])")

# Eastern Arabic and Persian digits. Several of them are missing from the Habibi ALG
# vocabulary (٣, ٦ and ٨ are absent), so they are always converted to ASCII digits.
_DIGIT_MAP = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DIGIT_MAP.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})

# Look-alike letters typed from Persian/Urdu keyboards, and symbols outside the vocabulary.
_LOOKALIKES = {
    ord("ک"): "ك",
    ord("ی"): "ي",
    ord("ھ"): "ه",
    ord("ۃ"): "ة",
    ord("٪"): "%",
    ord("“"): '"',
    ord("”"): '"',
    ord("’"): "'",
    ord("‘"): "'",
    ord("–"): "-",
    ord("—"): "-",
}

# Folding table used to build spelling keys (see ``fold``). It merges letters that
# Algerians use interchangeably when writing the same word.
_FOLD = {
    ord("أ"): "ا",
    ord("إ"): "ا",
    ord("آ"): "ا",
    ord("ٱ"): "ا",
    ord("ى"): "ي",
    ord("ة"): "ه",
    ord("ث"): "ت",
    ord("ذ"): "د",
    ord("ظ"): "ض",
    ord("ڨ"): "ق",
    ord("گ"): "ق",
    ord("ڭ"): "ق",
    ord("ڤ"): "ف",
    ord("پ"): "ب",
    ord("ؤ"): "و",
    ord("ئ"): "ي",
}


def _normalize_presentation_forms(text: str) -> str:
    """Map Arabic presentation forms (ﺐ, ﻻ, ﷲ ...) to their base letters."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0xFB50 <= code <= 0xFDFF or 0xFE70 <= code <= 0xFEFF:
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def strip_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", text)


def collapse_elongation(text: str) -> str:
    """Reduce expressive letter repetition ("بزااااف" -> "بزاف").

    Digits are left alone so that numbers such as 1000 or 0555 survive.
    """
    return _ELONGATION.sub(lambda m: m.group(0) if m.group(1).isdigit() else m.group(1), text)


def clean_characters(text: str, *, remove_diacritics: bool = True) -> str:
    """Apply the lossless character cleanup."""
    text = unicodedata.normalize("NFC", text)
    text = _normalize_presentation_forms(text)
    text = _ZERO_WIDTH.sub("", text)
    text = _TATWEEL.sub("", text)
    text = text.translate(_DIGIT_MAP).translate(_LOOKALIKES)
    if remove_diacritics:
        text = strip_diacritics(text)
    text = collapse_elongation(text)
    return tidy_spacing(text)


def tidy_spacing(text: str) -> str:
    text = _SPACES.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _PUNCT_NO_SPACE.sub(r"\1 ", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def fold(word: str) -> str:
    """Return the spelling key of an Arabic-script word.

    Two spellings of the same word ("ثلاثة" / "تلاتة" / "تلاته") share one key, which is
    what lets the lexicon map free writing onto a single canonical form.
    """
    word = strip_diacritics(_TATWEEL.sub("", word)).translate(_LOOKALIKES).translate(_FOLD)
    return collapse_elongation(word)
