"""Adapter around the original Habibi-TTS ALG checkpoint.

Facts this adapter relies on (checked against the released files, not assumed):

* Habibi is F5-TTS v1 Base (DiT flow matching, about 337M parameters) with the Vocos
  24 kHz vocoder. It reads raw characters; there is no phoneme input.
* The specialized ALG checkpoint takes no dialect token (only the Unified model does).
* There are no built-in speakers. The voice is whatever reference clip is supplied.
* Characters missing from ``vocab.txt`` are mapped to the blank token, i.e. skipped.

The original checkpoint is downloaded at a pinned revision and never modified;
fine-tuned checkpoints live elsewhere and are loaded through ``checkpoint_path``.
"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from pydantic import BaseModel

from ..inference.base import (
    EngineCapabilities,
    ReferenceVoice,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
)
from ..text_processing.segmenter import max_segment_bytes

SAMPLE_RATE = 24_000
# Upstream splits text so that reference + generated audio stay inside this window.
WINDOW_SECONDS = 22.0
# Upstream forces a very slow speed for texts under 10 bytes; pad instead of hitting it.
_MIN_TEXT_BYTES = 10


class HabibiConfig(BaseModel):
    repo_id: str = "SWivid/Habibi-TTS"
    # Pinned so a silent upstream update can never change production output.
    revision: str = "3ad11a152851245c002156526c5e1d0b12f2b9d5"
    variant: str = "Specialized/ALG"
    checkpoint_name: str = "model_100000.safetensors"
    models_dir: Path = Path("storage/models/original")
    # Set both to load a fine-tuned checkpoint instead of the original.
    checkpoint_path: Path | None = None
    vocab_path: Path | None = None
    model_version: str = "habibi-alg-original-100k"
    device: str | None = None
    nfe_step: int = 32
    cfg_strength: float = 2.0
    sway_sampling_coef: float = -1.0


class HabibiEngine(TTSEngine):
    name = "habibi-tts"

    def __init__(self, config: HabibiConfig | None = None) -> None:
        self.config = config or HabibiConfig()
        self.model_version = self.config.model_version
        self._model: Any = None
        self._vocoder: Any = None
        self._device: str | None = None
        self._vocab: frozenset[str] | None = None
        self._checkpoint: Path | None = None
        self._references: dict[tuple[str, float, str], tuple[Any, int, str]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ lifecycle

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            sample_rate=SAMPLE_RATE,
            zero_shot_cloning=True,
            speed_control=True,
            emotion_control=False,
            pitch_control=False,
            pause_control=False,
            phoneme_input=False,
            window_seconds=WINDOW_SECONDS,
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _resolve_files(self) -> tuple[Path, Path]:
        cfg = self.config
        if cfg.checkpoint_path and cfg.vocab_path:
            return cfg.checkpoint_path, cfg.vocab_path
        if cfg.checkpoint_path or cfg.vocab_path:
            raise ValueError("checkpoint_path and vocab_path must be set together")
        from huggingface_hub import hf_hub_download

        paths = [
            hf_hub_download(
                cfg.repo_id, f"{cfg.variant}/{name}", revision=cfg.revision, local_dir=cfg.models_dir
            )
            for name in (cfg.checkpoint_name, "vocab.txt")
        ]
        return Path(paths[0]), Path(paths[1])

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from importlib.resources import files

            import torch
            from f5_tts.infer.utils_infer import load_model, load_vocoder
            from hydra.utils import get_class
            from omegaconf import OmegaConf

            checkpoint, vocab = self._resolve_files()
            device = self.config.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model_cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
            mel_type = model_cfg.model.mel_spec.mel_spec_type
            self._model = load_model(
                get_class(f"f5_tts.model.{model_cfg.model.backbone}"),
                model_cfg.model.arch,
                str(checkpoint),
                mel_spec_type=mel_type,
                vocab_file=str(vocab),
                device=device,
            )
            self._vocoder = load_vocoder(vocoder_name=mel_type, device=device)
            self._mel_type = mel_type
            self._device = device
            self._checkpoint = checkpoint
            self._vocab = frozenset(vocab.read_text(encoding="utf-8").split("\n"))

    def unload(self) -> None:
        with self._lock:
            self._model = self._vocoder = None
            self._references.clear()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    @cached_property
    def checkpoint_sha256(self) -> str:
        """Fingerprint of the loaded weights, stored with every generated file."""
        if self._checkpoint is None:
            raise RuntimeError("engine is not loaded")
        digest = hashlib.sha256()
        with self._checkpoint.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    @property
    def device(self) -> str:
        if self._device is None:
            raise RuntimeError("engine is not loaded")
        return self._device

    # ------------------------------------------------------------------ helpers

    def unsupported_characters(self, text: str) -> set[str]:
        if self._vocab is None:
            raise RuntimeError("engine is not loaded")
        return {ch for ch in text if ch not in self._vocab and ch != "\n"}

    def _reference(self, reference: ReferenceVoice) -> tuple[Any, int, str]:
        """Load and cache a reference clip (upstream trims it to 12 s and tidies the text)."""
        import torch
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text

        path = reference.audio_path
        key = (str(path), path.stat().st_mtime, reference.transcript)
        if key not in self._references:
            processed, ref_text = preprocess_ref_audio_text(
                str(path), reference.transcript, show_info=lambda *_: None
            )
            data, sr = sf.read(processed, dtype="float32", always_2d=True)
            self._references[key] = (torch.from_numpy(data.T.copy()), sr, ref_text)
        return self._references[key]

    def max_text_bytes(self, reference: ReferenceVoice, speed: float = 1.0) -> int:
        audio, sr, ref_text = self._reference(reference)
        return max_segment_bytes(ref_text, audio.shape[-1] / sr, speed=speed, budget_seconds=WINDOW_SECONDS)

    # ------------------------------------------------------------------ synthesis

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.load()
        import torch
        from habibi_tts.infer.utils_infer import infer_batch_process

        text = request.text.strip()
        missing = self.unsupported_characters(text)
        if missing:
            raise ValueError(f"characters not in the model vocabulary: {sorted(missing)}")
        limit = self.max_text_bytes(request.reference, request.speed)
        size = len(text.encode("utf-8"))
        if size > limit:
            raise ValueError(
                f"text is {size} bytes, above the {limit}-byte limit for this reference; segment it"
            )
        if size < _MIN_TEXT_BYTES:
            text = text + " " * (_MIN_TEXT_BYTES - size)

        audio, sr, ref_text = self._reference(request.reference)
        seed = request.seed if request.seed is not None else random.randrange(2**31)
        cfg = self.config
        with self._lock:
            use_cuda = self._device is not None and self._device.startswith("cuda")
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(seed)
            started = time.perf_counter()
            wave, sample_rate, _ = next(
                infer_batch_process(
                    (audio, sr),
                    ref_text,
                    [text],
                    self._model,
                    self._vocoder,
                    mel_spec_type=self._mel_type,
                    progress=None,
                    nfe_step=cfg.nfe_step,
                    cfg_strength=cfg.cfg_strength,
                    sway_sampling_coef=cfg.sway_sampling_coef,
                    speed=request.speed,
                    device=self._device,
                    dialect_id=None,
                )
            )
            if use_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None

        if wave is None:
            raise RuntimeError("the model returned no audio")
        wave = np.asarray(wave, dtype=np.float32)
        duration = len(wave) / sample_rate
        return SynthesisResult(
            audio=wave,
            sample_rate=sample_rate,
            seed=seed,
            duration_seconds=duration,
            generation_seconds=elapsed,
            real_time_factor=elapsed / duration if duration else float("inf"),
            peak_vram_mb=peak,
        )
