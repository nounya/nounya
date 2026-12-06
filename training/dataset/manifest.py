"""Dataset manifest: one labelled row per recorded clip, and its quality gate.

A manifest is a CSV (a spreadsheet export works) with the columns of ``ClipRecord``.
``validate_manifest`` measures every audio file and checks every transcript, so a
dataset is never sent to paid GPU training before its problems are known.

The model only learns from audio and text. The other labels exist to select subsets
(one voice, one style), to pick reference clips, and to prove consent.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field, ValidationError

from ai_engine.text_processing import AlgerianTextNormalizer, NormalizerConfig
from ai_engine.text_processing.chars import ARABIC_LETTER

Gender = Literal["male", "female"]
Dialect = Literal["alg_standard", "algiers", "oran", "constantine"]
Style = Literal[
    "neutral", "commercial", "luxury", "energetic", "promotional", "emotional",
    "professional", "storytelling", "urgent", "friendly", "documentary",
]  # fmt: skip
Emotion = Literal["neutral", "happy", "warm", "excited", "urgent", "calm", "serious"]
Quality = Literal["A", "B", "reject"]
Level = Literal["error", "warning"]

MODEL_SAMPLE_RATE = 24_000
# The F5-TTS trainer silently drops clips outside 0.3-30 s.
MIN_SECONDS, MAX_SECONDS = 1.0, 30.0
RECOMMENDED_SECONDS = (3.0, 20.0)
# Arabic letters per second. Outside this range the text and audio rarely match.
MIN_CPS, MAX_CPS = 4.0, 25.0

_ARABIC = re.compile(f"[{ARABIC_LETTER}]")
_NOT_SPOKEN = re.compile(r"[A-Za-zÀ-ÿ\d]")


class ClipRecord(BaseModel):
    audio_file: str = Field(min_length=1)
    text: str = Field(min_length=1)
    speaker_id: str = Field(min_length=1)
    gender: Gender
    dialect: Dialect
    style: Style = "neutral"
    emotion: Emotion = "neutral"
    quality: Quality = "A"
    # Reference of the signed consent/licence covering this speaker's recordings.
    consent_ref: str = ""
    notes: str = ""


class Issue(BaseModel):
    level: Level
    code: str
    message: str


class ClipReport(BaseModel):
    row: int
    audio_file: str
    record: ClipRecord | None = None
    seconds: float | None = None
    sample_rate: int | None = None
    issues: list[Issue] = Field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.record is not None and not any(i.level == "error" for i in self.issues)


class DatasetReport(BaseModel):
    clips: list[ClipReport]

    @property
    def accepted(self) -> list[ClipReport]:
        return [c for c in self.clips if c.accepted]

    def summary(self) -> dict:
        accepted = self.accepted
        per_speaker: dict[str, float] = defaultdict(float)
        for clip in accepted:
            assert clip.record is not None and clip.seconds is not None
            per_speaker[clip.record.speaker_id] += clip.seconds
        codes = Counter(f"{i.level}:{i.code}" for c in self.clips for i in c.issues)
        return {
            "clips_total": len(self.clips),
            "clips_accepted": len(accepted),
            "hours_accepted": round(sum(per_speaker.values()) / 3600, 3),
            "minutes_per_speaker": {s: round(v / 60, 2) for s, v in sorted(per_speaker.items())},
            "issues": dict(sorted(codes.items())),
        }


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(fh)]


def _audio_issues(audio: np.ndarray, sample_rate: int) -> list[Issue]:
    issues: list[Issue] = []
    mono = audio.mean(axis=1)
    seconds = len(mono) / sample_rate
    if audio.shape[1] > 1:
        issues.append(Issue(level="warning", code="not_mono", message="stereo file, will be downmixed"))
    if sample_rate < MODEL_SAMPLE_RATE:
        issues.append(
            Issue(
                level="error",
                code="low_sample_rate",
                message=f"{sample_rate} Hz is below {MODEL_SAMPLE_RATE} Hz",
            )
        )
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        issues.append(
            Issue(
                level="error",
                code="bad_duration",
                message=f"{seconds:.1f} s, allowed {MIN_SECONDS}-{MAX_SECONDS} s",
            )
        )
    elif not RECOMMENDED_SECONDS[0] <= seconds <= RECOMMENDED_SECONDS[1]:
        issues.append(Issue(level="warning", code="unusual_duration", message=f"{seconds:.1f} s"))
    if len(mono) == 0:
        return issues

    peak = float(np.max(np.abs(mono)))
    if float(np.mean(np.abs(mono) >= 0.999)) > 0.001:
        issues.append(
            Issue(level="error", code="clipping", message="more than 0.1% of samples are saturated")
        )
    if peak < 0.05:
        issues.append(Issue(level="error", code="too_quiet", message=f"peak level {peak:.3f}"))

    frame = max(1, int(sample_rate * 0.02))
    usable = len(mono) // frame * frame
    if usable:
        rms = np.sqrt(np.mean(mono[:usable].reshape(-1, frame) ** 2, axis=1))
        db = 20 * np.log10(np.maximum(rms, 1e-7))
        # Heuristic: the quietest 2% of frames (pauses, clip edges) approximate the
        # room noise. A clip with no pause at all will read as noisier than it is.
        quietest = np.sort(db)[: max(5, len(db) // 50)]
        floor = float(np.mean(quietest))
        if floor > -45.0:
            issues.append(
                Issue(level="warning", code="noise_floor", message=f"quietest frames at {floor:.0f} dBFS")
            )
        voiced = np.flatnonzero(db > max(floor + 15.0, -40.0))
        if len(voiced):
            lead, trail = voiced[0] * 0.02, (len(db) - 1 - voiced[-1]) * 0.02
            if max(lead, trail) > 1.0:
                issues.append(
                    Issue(
                        level="warning",
                        code="edge_silence",
                        message=f"{lead:.1f} s before, {trail:.1f} s after",
                    )
                )
    return issues


def _text_issues(text: str, seconds: float | None, normalizer: AlgerianTextNormalizer) -> list[Issue]:
    issues: list[Issue] = []
    if _NOT_SPOKEN.search(text):
        issues.append(
            Issue(
                level="error",
                code="not_spoken_form",
                message="digits or Latin letters: write exactly what is said, in Arabic letters",
            )
        )
    else:
        suggested = normalizer.normalize(text).text
        if suggested != text:
            issues.append(Issue(level="warning", code="spelling", message=f"suggested: {suggested}"))
    letters = len(_ARABIC.findall(text))
    if letters == 0:
        issues.append(Issue(level="error", code="no_arabic_text", message="transcript has no Arabic letters"))
    elif seconds:
        cps = letters / seconds
        if not MIN_CPS <= cps <= MAX_CPS:
            issues.append(
                Issue(
                    level="error",
                    code="text_audio_mismatch",
                    message=f"{cps:.1f} letters/s (expected {MIN_CPS:.0f}-{MAX_CPS:.0f}): text and audio probably differ",
                )
            )
    return issues


def validate_manifest(
    manifest: Path, audio_root: Path | None = None, *, require_consent: bool = True
) -> DatasetReport:
    audio_root = audio_root or manifest.parent
    normalizers: dict[str, AlgerianTextNormalizer] = {}
    seen_files: set[str] = set()
    seen_texts: set[tuple[str, str]] = set()
    reports: list[ClipReport] = []

    for index, raw in enumerate(read_manifest(manifest), start=2):  # row 1 is the header
        report = ClipReport(row=index, audio_file=raw.get("audio_file", ""))
        reports.append(report)
        try:
            record = ClipRecord.model_validate({k: v for k, v in raw.items() if v != ""})
        except ValidationError as exc:
            for error in exc.errors():
                field = ".".join(str(p) for p in error["loc"])
                report.issues.append(
                    Issue(level="error", code="bad_label", message=f"{field}: {error['msg']}")
                )
            continue
        report.record = record

        if record.quality == "reject":
            report.issues.append(
                Issue(level="error", code="rejected", message="marked reject by the labeller")
            )
        if require_consent and not record.consent_ref:
            report.issues.append(Issue(level="error", code="no_consent", message="consent_ref is empty"))
        if record.audio_file in seen_files:
            report.issues.append(Issue(level="error", code="duplicate_file", message="file listed twice"))
        seen_files.add(record.audio_file)
        if (record.speaker_id, record.text) in seen_texts:
            report.issues.append(
                Issue(level="warning", code="duplicate_text", message="same text, same speaker")
            )
        seen_texts.add((record.speaker_id, record.text))

        path = audio_root / record.audio_file
        if not path.is_file():
            report.issues.append(Issue(level="error", code="missing_file", message=str(path)))
        else:
            try:
                audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            except (sf.LibsndfileError, OSError, ValueError) as exc:
                report.issues.append(Issue(level="error", code="unreadable", message=str(exc)))
            else:
                report.sample_rate = sample_rate
                report.seconds = len(audio) / sample_rate
                report.issues.extend(_audio_issues(audio, sample_rate))

        normalizer = normalizers.setdefault(
            record.dialect, AlgerianTextNormalizer(NormalizerConfig(dialect=record.dialect))
        )
        report.issues.extend(_text_issues(record.text, report.seconds, normalizer))
    return DatasetReport(clips=reports)


def export_f5_metadata(report: DatasetReport, audio_root: Path, out_csv: Path) -> int:
    """Write accepted clips in the format the F5-TTS trainer reads (audio_file|text)."""
    rows = []
    for clip in report.accepted:
        assert clip.record is not None
        rows.append(
            (str((audio_root / clip.record.audio_file).resolve()), clip.record.text.replace("|", " "))
        )
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\")
        writer.writerow(["audio_file", "text"])
        writer.writerows(rows)
    return len(rows)


def write_report(report: DatasetReport, out_json: Path) -> None:
    payload = {
        "summary": report.summary(),
        "clips": [c.model_dump(exclude={"record"}) | {"accepted": c.accepted} for c in report.clips],
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
