import csv
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from training.dataset.manifest import export_f5_metadata, validate_manifest

HEADER = [
    "audio_file",
    "text",
    "speaker_id",
    "gender",
    "dialect",
    "style",
    "emotion",
    "quality",
    "consent_ref",
]
TEXT = "مرحبا بيكم في محلنا الجديد، كل يوم عندنا حاجة جديدة"


def _speech_like(seconds: float, sample_rate: int = 48_000, level: float = 0.3) -> np.ndarray:
    """A tone with silent edges and a very quiet background, standing in for clean speech."""
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    wave = level * np.sin(2 * np.pi * 180 * t)
    edge = int(0.1 * sample_rate)
    wave[:edge] = wave[-edge:] = 0
    return (wave + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def _dataset(tmp_path: Path, rows: list[dict], audio: dict[str, tuple[np.ndarray, int]]) -> Path:
    for name, (wave, sample_rate) in audio.items():
        sf.write(tmp_path / name, wave, sample_rate, subtype="PCM_24")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def _row(**overrides: str) -> dict:
    base = {
        "audio_file": "a.wav", "text": TEXT, "speaker_id": "spk01", "gender": "female",
        "dialect": "alg_standard", "style": "commercial", "emotion": "warm", "quality": "A",
        "consent_ref": "CONTRACT-001",
    }  # fmt: skip
    return base | overrides


def _codes(report, index: int = 0) -> set[str]:
    return {i.code for i in report.clips[index].issues}


def test_clean_clip_is_accepted_and_exported(tmp_path: Path) -> None:
    manifest = _dataset(tmp_path, [_row()], {"a.wav": (_speech_like(5.0), 48_000)})
    report = validate_manifest(manifest)
    assert report.clips[0].issues == []
    assert report.summary()["clips_accepted"] == 1
    assert report.summary()["minutes_per_speaker"] == {"spk01": pytest.approx(5 / 60, abs=0.01)}

    out = tmp_path / "metadata.csv"
    assert export_f5_metadata(report, tmp_path, out) == 1
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "audio_file|text"
    assert lines[1] == f"{(tmp_path / 'a.wav').resolve()}|{TEXT}"


def test_audio_problems_are_detected(tmp_path: Path) -> None:
    clipped = np.clip(_speech_like(5.0, level=3.0), -1.0, 1.0)
    audio = {
        "clipped.wav": (clipped, 48_000),
        "short.wav": (_speech_like(0.5), 48_000),
        "lowrate.wav": (_speech_like(5.0, 16_000), 16_000),
        "quiet.wav": (_speech_like(5.0, level=0.01), 48_000),
        "noisy.wav": (
            _speech_like(5.0) + 0.05 * np.random.default_rng(1).standard_normal(240_000).astype("f4"),
            48_000,
        ),
    }
    rows = [_row(audio_file=name, text=f"{TEXT} {i}".replace(str(i), "")) for i, name in enumerate(audio)]
    rows.append(_row(audio_file="missing.wav"))
    report = validate_manifest(_dataset(tmp_path, rows, audio))
    assert "clipping" in _codes(report, 0)
    assert "bad_duration" in _codes(report, 1)
    assert "low_sample_rate" in _codes(report, 2)
    assert "too_quiet" in _codes(report, 3)
    assert "noise_floor" in _codes(report, 4) and report.clips[4].accepted
    assert "missing_file" in _codes(report, 5)
    assert report.summary()["clips_accepted"] == 1


def test_transcript_problems_are_detected(tmp_path: Path) -> None:
    audio = {f"{n}.wav": (_speech_like(5.0), 48_000) for n in "abcd"}
    rows = [
        _row(audio_file="a.wav", text="السعر 2500 دج في المحل الجديد تاعنا اليوم"),
        _row(audio_file="b.wav", text="مرحبا"),
        _row(audio_file="c.wav", text="هدا العرض تاع الاسبوع، تلاتة كيلو بتمن واحد برك"),
        _row(audio_file="d.wav", consent_ref="", dialect="mars"),
    ]
    report = validate_manifest(_dataset(tmp_path, rows, audio))
    assert "not_spoken_form" in _codes(report, 0)
    assert "text_audio_mismatch" in _codes(report, 1)
    # Spelling variants only produce a suggestion; the clip stays usable.
    assert _codes(report, 2) == {"spelling"} and report.clips[2].accepted
    assert "bad_label" in _codes(report, 3)


def test_consent_rejects_and_duplicates(tmp_path: Path) -> None:
    audio = {"a.wav": (_speech_like(5.0), 48_000), "b.wav": (_speech_like(5.0), 48_000)}
    rows = [_row(consent_ref=""), _row(audio_file="b.wav", quality="reject"), _row()]
    manifest = _dataset(tmp_path, rows, audio)
    report = validate_manifest(manifest)
    assert "no_consent" in _codes(report, 0)
    assert "rejected" in _codes(report, 1)
    assert "duplicate_file" in _codes(report, 2)
    assert report.accepted == []
    relaxed = validate_manifest(manifest, require_consent=False)
    assert relaxed.clips[0].accepted
