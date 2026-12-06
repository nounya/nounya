"""Engine-agnostic TTS interface.

The rest of the studio talks to ``TTSEngine`` only, so another model can replace or
sit next to Habibi without touching the API, the text layer or the UI.
``EngineCapabilities`` states plainly what an engine cannot do, so higher layers
never pretend to offer a control the model does not have.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class EngineCapabilities(BaseModel):
    sample_rate: int
    zero_shot_cloning: bool
    speed_control: bool
    # Explicit controls. For Habibi these are False: style and emotion only come from
    # the reference recording and from the data the model was fine-tuned on.
    emotion_control: bool
    pitch_control: bool
    pause_control: bool
    phoneme_input: bool
    # Reference and generated audio share one window of this many seconds.
    window_seconds: float


class ReferenceVoice(BaseModel):
    """A recording of the target voice and exactly what is said in it."""

    audio_path: Path
    transcript: str = Field(min_length=1)


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1)
    reference: ReferenceVoice
    speed: float = Field(default=1.0, gt=0.3, le=2.0)
    seed: int | None = None


class SynthesisResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    audio: np.ndarray
    sample_rate: int
    seed: int
    duration_seconds: float
    generation_seconds: float
    # Generation time divided by audio duration; below 1.0 is faster than real time.
    real_time_factor: float
    peak_vram_mb: float | None = None


class TTSEngine(ABC):
    name: str
    model_version: str

    @property
    @abstractmethod
    def capabilities(self) -> EngineCapabilities: ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def load(self) -> None:
        """Load weights into memory once; later calls are no-ops."""

    @abstractmethod
    def unload(self) -> None:
        """Release the model so an idle GPU is not held."""

    @abstractmethod
    def synthesize(self, request: SynthesisRequest) -> SynthesisResult: ...

    @abstractmethod
    def unsupported_characters(self, text: str) -> set[str]:
        """Characters the model would silently skip."""

    @abstractmethod
    def max_text_bytes(self, reference: ReferenceVoice, speed: float = 1.0) -> int:
        """Largest text (UTF-8 bytes) that fits one generation with this reference."""
