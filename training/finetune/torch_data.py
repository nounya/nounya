"""The training dataset, read with soundfile.

Same items as the F5-TTS ``CustomDataset`` (mel spectrogram + text), but audio is read
with soundfile instead of ``torchaudio.load``, whose backend changes between torchaudio
releases (recent ones need the separate torchcodec package).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from f5_tts.model.dataset import CustomDataset


class SoundfileDataset(CustomDataset):  # type: ignore[misc]
    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.data[index]
        audio, sample_rate = sf.read(row["audio_path"], dtype="float32", always_2d=True)
        wave = torch.from_numpy(np.ascontiguousarray(audio.mean(axis=1))).unsqueeze(0)
        if sample_rate != self.target_sample_rate:
            import torchaudio.functional

            wave = torchaudio.functional.resample(wave, sample_rate, self.target_sample_rate)
        mel = self.mel_spectrogram(wave).squeeze(0)
        return {"mel_spec": mel, "text": row["text"]}


def load_training_set(data_dir: Path, mel_spec_kwargs: dict[str, Any]) -> SoundfileDataset:
    from datasets import Dataset

    table = Dataset.from_file(str(data_dir / "raw.arrow"))
    durations = json.loads((data_dir / "duration.json").read_text(encoding="utf-8"))["duration"]
    return SoundfileDataset(table, durations=durations, **mel_spec_kwargs)
