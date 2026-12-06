"""Join per-segment audio into one take, with silences chosen by punctuation.

The model cannot be told where to pause, so rhythm between sentences is set here.
Nothing is ever cut from the speech itself: duration changes only through speaking
speed and through these silences.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from ..text_processing.segmenter import Boundary


class PauseProfile(BaseModel):
    """Silence (seconds) inserted after a segment, by the boundary that ended it."""

    clause: float = Field(default=0.12, ge=0)
    sentence: float = Field(default=0.35, ge=0)
    paragraph: float = Field(default=0.60, ge=0)

    def seconds(self, boundary: Boundary) -> float:
        return {"clause": self.clause, "sentence": self.sentence, "paragraph": self.paragraph, "end": 0.0}[
            boundary
        ]

    def scaled(self, factor: float) -> PauseProfile:
        return PauseProfile(
            clause=self.clause * factor, sentence=self.sentence * factor, paragraph=self.paragraph * factor
        )


def _edge_fade(wave: np.ndarray, sample_rate: int, seconds: float = 0.008) -> np.ndarray:
    """Tiny fade at both ends so a join next to silence never clicks."""
    n = min(int(sample_rate * seconds), len(wave) // 2)
    if n == 0:
        return wave
    wave = wave.astype(np.float32, copy=True)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    wave[:n] *= ramp
    wave[-n:] *= ramp[::-1]
    return wave


def assemble(
    waves: list[np.ndarray], boundaries: list[Boundary], sample_rate: int, pauses: PauseProfile | None = None
) -> np.ndarray:
    if len(waves) != len(boundaries):
        raise ValueError("one boundary is required per segment")
    if not waves:
        return np.zeros(0, dtype=np.float32)
    pauses = pauses or PauseProfile()
    parts: list[np.ndarray] = []
    for wave, boundary in zip(waves, boundaries):
        parts.append(_edge_fade(wave, sample_rate))
        silence = int(sample_rate * pauses.seconds(boundary))
        if silence:
            parts.append(np.zeros(silence, dtype=np.float32))
    return np.concatenate(parts)
