"""Turn a validated manifest into the files the F5-TTS trainer reads.

Output folder (``--out``):

* ``raw.arrow`` and ``duration.json``: the training clips, in the trainer's format;
* ``vocab.txt``: a copy of the original model's vocabulary (it must never change);
* ``references.json``: a few clips held out of training, used as reference voices
  when checkpoints are compared;
* ``dataset_info.json``: counts, hours, and why each excluded clip was excluded.

Text is written exactly as Habibi reads it at inference time: the plain transcript,
character by character. The upstream ``prepare_csv_wavs`` script is not used because
it rewrites some characters and spacing for Chinese and English, which would make
training text differ from inference text.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from training.dataset.manifest import ClipReport, validate_manifest

# References are picked from this duration range: long enough to carry the voice,
# short enough to leave room in the 22 s window for the generated text.
REFERENCE_SECONDS = (5.0, 10.0)
_IDEAL_REFERENCE_SECONDS = 7.0


@dataclass
class TrainingSetReport:
    clips_in_manifest: int
    clips_train: int
    seconds_train: float
    references: list[dict[str, Any]]
    excluded: dict[str, int]
    speakers: dict[str, float]
    warnings: dict[str, int]
    qualities: list[str]
    consent_checked: bool
    vocab_sha256: str
    manifest_sha256: str
    unknown_characters: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "clips_in_manifest": self.clips_in_manifest,
            "clips_train": self.clips_train,
            "hours_train": round(self.seconds_train / 3600, 3),
            "minutes_per_speaker": {k: round(v / 60, 2) for k, v in sorted(self.speakers.items())},
            "references": self.references,
            "excluded": dict(sorted(self.excluded.items())),
            "warnings_kept": dict(sorted(self.warnings.items())),
            "unknown_characters": dict(sorted(self.unknown_characters.items())),
            "qualities": self.qualities,
            "consent_checked": self.consent_checked,
            "vocab_sha256": self.vocab_sha256,
            "manifest_sha256": self.manifest_sha256,
        }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_vocab(path: Path) -> set[str]:
    """Characters of a ``vocab.txt`` (one per line; a line holding a space is the space)."""
    text = path.read_text(encoding="utf-8")
    return {line for line in text.split("\n") if line}


def _pick_references(clips: list[ClipReport], count: int) -> list[ClipReport]:
    """One clip per speaker, alternating genders: fewest warnings first, then closest to 7 s."""
    candidates: dict[str, list[ClipReport]] = defaultdict(list)
    for clip in clips:
        assert clip.record is not None and clip.seconds is not None
        if REFERENCE_SECONDS[0] <= clip.seconds <= REFERENCE_SECONDS[1] and clip.record.quality == "A":
            candidates[clip.record.speaker_id].append(clip)
    best = {
        speaker: min(
            found,
            key=lambda c: (len(c.issues), abs((c.seconds or 0) - _IDEAL_REFERENCE_SECONDS), c.audio_file),
        )
        for speaker, found in candidates.items()
    }
    by_gender: dict[str, list[ClipReport]] = defaultdict(list)
    # Speakers with the most material first: their voice is the one training shapes most.
    totals: dict[str, float] = defaultdict(float)
    for clip in clips:
        assert clip.record is not None
        totals[clip.record.speaker_id] += clip.seconds or 0.0
    for speaker in sorted(best, key=lambda s: (-totals[s], s)):
        record = best[speaker].record
        assert record is not None
        by_gender[record.gender].append(best[speaker])
    picked: list[ClipReport] = []
    queues = [by_gender[g] for g in sorted(by_gender)]
    while len(picked) < count and any(queues):
        for queue in queues:
            if queue and len(picked) < count:
                picked.append(queue.pop(0))
    return picked


def build_training_set(
    manifest: Path,
    audio_root: Path,
    out_dir: Path,
    vocab_path: Path,
    *,
    qualities: tuple[str, ...] = ("A",),
    require_consent: bool = True,
    reference_count: int = 3,
) -> TrainingSetReport:
    """Validate ``manifest`` and write the training files to ``out_dir``."""
    from datasets.arrow_writer import ArrowWriter

    report = validate_manifest(manifest, audio_root, require_consent=require_consent)
    vocab = read_vocab(vocab_path)
    excluded: Counter[str] = Counter()
    warnings: Counter[str] = Counter()
    unknown: Counter[str] = Counter()
    usable: list[ClipReport] = []
    for clip in report.clips:
        if not clip.accepted:
            codes = sorted({i.code for i in clip.issues if i.level == "error"}) or ["invalid"]
            excluded["validator:" + "+".join(codes)] += 1
            continue
        assert clip.record is not None
        if clip.record.quality not in qualities:
            excluded[f"quality_{clip.record.quality}"] += 1
            continue
        missing = {ch for ch in clip.record.text if ch not in vocab}
        if missing:
            # The model would silently skip these characters: the text would no longer
            # match the audio.
            unknown.update(missing)
            excluded["character_not_in_vocab"] += 1
            continue
        usable.append(clip)

    references = _pick_references(usable, reference_count)
    held_out = {c.audio_file for c in references}
    train = [c for c in usable if c.audio_file not in held_out]
    if not train:
        raise ValueError(f"no usable clip left for training: {dict(excluded)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    speakers: dict[str, float] = defaultdict(float)
    for clip in train:
        assert clip.record is not None and clip.seconds is not None
        rows.append(
            {
                "audio_path": str((audio_root / clip.record.audio_file).resolve()),
                "text": clip.record.text,
                "duration": clip.seconds,
            }
        )
        speakers[clip.record.speaker_id] += clip.seconds
        warnings.update(i.code for i in clip.issues)
    with ArrowWriter(path=str(out_dir / "raw.arrow")) as writer:
        for row in rows:
            writer.write(row)
        writer.finalize()
    (out_dir / "duration.json").write_text(
        json.dumps({"duration": [r["duration"] for r in rows]}), encoding="utf-8"
    )
    if vocab_path.resolve() != (out_dir / "vocab.txt").resolve():
        shutil.copyfile(vocab_path, out_dir / "vocab.txt")

    reference_rows: list[dict[str, Any]] = []
    for clip in references:
        assert clip.record is not None
        reference_rows.append(
            {
                "name": f"ref{len(reference_rows) + 1}_{clip.record.gender}",
                "audio_path": str((audio_root / clip.record.audio_file).resolve()),
                "text": clip.record.text,
                "speaker_id": clip.record.speaker_id,
                "gender": clip.record.gender,
                "seconds": round(clip.seconds or 0.0, 2),
            }
        )
    (out_dir / "references.json").write_text(
        json.dumps(reference_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    result = TrainingSetReport(
        clips_in_manifest=len(report.clips),
        clips_train=len(rows),
        seconds_train=sum(r["duration"] for r in rows),
        references=reference_rows,
        excluded=dict(excluded),
        speakers=dict(speakers),
        warnings=dict(warnings),
        qualities=list(qualities),
        consent_checked=require_consent,
        vocab_sha256=file_sha256(vocab_path),
        manifest_sha256=file_sha256(manifest),
        unknown_characters=dict(unknown),
    )
    (out_dir / "dataset_info.json").write_text(
        json.dumps(result.to_json(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build the F5-TTS training files from a manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True, help="vocab.txt of the original model")
    parser.add_argument("--qualities", default="A", help="comma separated: A or A,B")
    parser.add_argument("--references", type=int, default=3, help="clips held out as reference voices")
    parser.add_argument("--no-consent-check", action="store_true", help="internal experiments only")
    args = parser.parse_args(argv)
    result = build_training_set(
        args.manifest,
        args.audio_root or args.manifest.parent,
        args.out,
        args.vocab,
        qualities=tuple(q.strip() for q in args.qualities.split(",") if q.strip()),
        require_consent=not args.no_consent_check,
        reference_count=args.references,
    )
    print(json.dumps(result.to_json(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
