"""Dialect profiles: how one canonical spelling is rendered for a regional voice.

The writer never chooses between "ثلاثة" and "تلاتة". The text is first brought to a
canonical spelling, then the profile of the selected voice decides the regional form.

Only rules that are safe to apply to every word live here. The Oran and Constantine
profiles are deliberately empty placeholders: their differences are mostly lexical
and must be filled in by native reviewers through ``word_overrides``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DialectProfile:
    id: str
    name: str
    char_map: dict[str, str] = field(default_factory=dict)
    word_overrides: dict[str, str] = field(default_factory=dict)
    provisional: bool = False

    def render(self, word: str) -> str:
        if word in self.word_overrides:
            return self.word_overrides[word]
        if not self.char_map:
            return word
        return "".join(self.char_map.get(ch, ch) for ch in word)


PROFILES: dict[str, DialectProfile] = {
    p.id: p
    for p in [
        DialectProfile(id="alg_standard", name="Algerian standard Darija"),
        DialectProfile(
            id="algiers",
            name="Algiers",
            # Urban Algiers speech merges the interdentals into plain stops.
            char_map={"ث": "ت", "ذ": "د", "ظ": "ض"},
        ),
        DialectProfile(id="oran", name="Oran", provisional=True),
        DialectProfile(id="constantine", name="Constantine", provisional=True),
    ]
}


def get_profile(dialect_id: str) -> DialectProfile:
    try:
        return PROFILES[dialect_id]
    except KeyError:
        raise ValueError(f"unknown dialect '{dialect_id}', expected one of {sorted(PROFILES)}") from None
