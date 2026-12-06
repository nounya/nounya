"""Numbers, prices and phone numbers spoken the Algerian way.

Words are produced in one canonical spelling (with ث). Regional pronunciation, for
example the Algiers "تلاتة", is applied afterwards by the dialect profile, so this
module never has to know about dialects.
"""

from __future__ import annotations

from typing import Literal

PriceStyle = Literal["dinar", "centime"]

_UNITS = ["صفر", "واحد", "زوج", "ثلاثة", "ربعة", "خمسة", "ستة", "سبعة", "ثمنية", "تسعة", "عشرة"]
# Inside compounds Algerians say "ثنين وعشرين", never "زوج وعشرين".
_COMPOUND_UNITS = ["", "واحد", "ثنين", "ثلاثة", "ربعة", "خمسة", "ستة", "سبعة", "ثمنية", "تسعة"]
_TEENS = {
    11: "حداش",
    12: "ثناش",
    13: "ثلطاش",
    14: "ربعطاش",
    15: "خمسطاش",
    16: "سطاش",
    17: "سبعطاش",
    18: "ثمنطاش",
    19: "تسعطاش",
}
_TENS = {
    20: "عشرين",
    30: "ثلاثين",
    40: "ربعين",
    50: "خمسين",
    60: "ستين",
    70: "سبعين",
    80: "ثمانين",
    90: "تسعين",
}
_HUNDREDS = ["", "مية", "ميتين", "ثلاثمية", "ربعمية", "خمسمية", "ستمية", "سبعمية", "ثمنمية", "تسعمية"]
# Short forms used directly before a counted plural noun ("خمس آلاف").
_SHORT = {3: "ثلاث", 4: "ربع", 5: "خمس", 6: "ست", 7: "سبع", 8: "ثمن", 9: "تسع", 10: "عشر"}

# (singular, dual, plural) for each power of 1000.
_SCALES = [
    (1_000_000_000, ("مليار", "زوج ملاير", "ملاير")),
    (1_000_000, ("مليون", "زوج ملاين", "ملاين")),
    (1_000, ("ألف", "ألفين", "آلاف")),
]

MAX_NUMBER = 999_999_999_999


def _join(parts: list[str]) -> str:
    """Join number groups with the conjunction attached to the following word."""
    return " و".join(p for p in parts if p)


def _below_hundred(n: int) -> str:
    if n <= 10:
        return _UNITS[n]
    if n < 20:
        return _TEENS[n]
    tens, unit = divmod(n, 10)
    if unit == 0:
        return _TENS[n]
    return f"{_COMPOUND_UNITS[unit]} و{_TENS[tens * 10]}"


def _below_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    return _join([_HUNDREDS[hundreds], _below_hundred(rest) if rest else ""])


def _count(k: int, forms: tuple[str, str, str]) -> str:
    """Say ``k`` units of a scale word, e.g. 3 x thousand -> "ثلاث آلاف"."""
    singular, dual, plural = forms
    if k == 1:
        return singular
    if k == 2:
        return dual
    if 3 <= k <= 10:
        return f"{_SHORT[k]} {plural}"
    hundreds, rest = divmod(k, 100)
    if hundreds and 1 <= rest <= 10:
        return _join([_HUNDREDS[hundreds], _count(rest, forms)])
    return f"{_below_thousand(k)} {singular}"


def number_to_words(n: int) -> str:
    """Convert a non-negative integer to Algerian Darija words."""
    if n < 0:
        return f"ناقص {number_to_words(-n)}"
    if n > MAX_NUMBER:
        raise ValueError(f"number too large to verbalize: {n}")
    if n == 0:
        return _UNITS[0]
    if n < 1000:
        return _below_thousand(n)
    parts: list[str] = []
    for value, forms in _SCALES:
        k, n = divmod(n, value)
        if k:
            parts.append(_count(k, forms))
    if n:
        parts.append(_below_thousand(n))
    return _join(parts)


def decimal_to_words(integer_part: int, fraction_digits: str) -> str:
    """Say a decimal number; the fraction is read as a whole number ("فاصل خمسة")."""
    fraction = fraction_digits.rstrip("0")
    if not fraction:
        return number_to_words(integer_part)
    leading_zeros = len(fraction) - len(fraction.lstrip("0"))
    spoken_fraction = " ".join(["صفر"] * leading_zeros + [number_to_words(int(fraction))])
    return f"{number_to_words(integer_part)} فاصل {spoken_fraction}"


def price_to_words(amount: int, style: PriceStyle = "dinar") -> str:
    """Say a price in Algerian dinars.

    ``dinar`` reads the written amount ("ألفين وخمسمية دينار"). ``centime`` is the
    everyday street convention where the amount is counted in centimes and the unit is
    dropped (2500 DA -> "ميتين وخمسين ألف"); it is opt-in because ads usually avoid it.
    """
    if style == "centime":
        return number_to_words(amount * 100)
    if amount == 1:
        return "دينار"
    if amount == 2:
        return "زوج دنانير"
    noun = "دنانير" if 3 <= amount % 100 <= 10 else "دينار"
    return f"{number_to_words(amount)} {noun}"


def digits_to_words(digits: str) -> str:
    """Read a digit string one digit at a time (codes, references, leading zeros)."""
    return " ".join("زيرو" if d == "0" else _UNITS[int(d)] for d in digits)


def phone_to_words(digits: str) -> str:
    """Read a phone number in groups, the way it is dictated in Algeria.

    Mobile numbers go in pairs (05 55 12 34 56); numbers with an odd digit count
    start with a three-digit area code (021 12 34 56).
    """
    head = 3 if len(digits) % 2 else 2
    groups = [digits[:head]] + [digits[i : i + 2] for i in range(head, len(digits), 2)]
    spoken = []
    for group in groups:
        zeros = len(group) - len(group.lstrip("0"))
        rest = group[zeros:]
        spoken.append(" ".join(["زيرو"] * zeros + ([number_to_words(int(rest))] if rest else [])))
    return "، ".join(spoken)


def spelling_sensitive_words() -> list[str]:
    """Number words whose spelling varies between writers (ث/ت and ة/ه).

    They seed the spelling lexicon so that "تلاتة" or "ثلاثه" typed by a writer is
    recognized as the same word as the canonical "ثلاثة". "ثنين" is left out because
    its key collides with "تنين" (dragon).
    """
    words = [*_UNITS[1:], *_TEENS.values(), *_TENS.values(), *_HUNDREDS[1:], *_SHORT.values()]
    return [w for w in words if w != "ثنين" and (set(w) & set("ثة"))]
