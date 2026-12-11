from __future__ import annotations

import csv
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from training.finetune.benchmark import estimate
from training.finetune.dataset import build_training_set, read_vocab
from training.finetune.evaluate import list_versions
from training.finetune.pack import pack

COLUMNS = [
    "audio_file",
    "text",
    "speaker_id",
    "gender",
    "dialect",
    "style",
    "emotion",
    "quality",
    "consent_ref",
    "notes",
]
TEXT = "التوصيل متوفر إلى ثمنية وخمسين ولاية"  # 31 Arabic letters


def _speechlike(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(24_000 * seconds)) / 24_000
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)
    return (0.3 * envelope * np.sin(2 * np.pi * 180 * t) + 0.01 * rng.standard_normal(len(t))).astype(
        np.float32
    )


def _dataset(tmp_path: Path, rows: list[dict[str, str | float]]) -> Path:
    root = tmp_path / "clips"
    root.mkdir()
    records = []
    for index, row in enumerate(rows):
        name = f"clip_{index}.wav"
        sf.write(root / name, _speechlike(float(row.pop("seconds")), index), 24_000)
        records.append({"audio_file": name, "text": TEXT, "dialect": "alg_standard", "quality": "A"} | row)
    manifest = root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    return manifest


def _vocab(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join([" ", *sorted(set(TEXT + extra) - {" "})]) + "\n", encoding="utf-8")
    return path


def test_read_vocab_keeps_the_space_line(tmp_path: Path) -> None:
    assert " " in read_vocab(_vocab(tmp_path)) and "" not in read_vocab(_vocab(tmp_path))


def test_build_training_set_filters_and_holds_out_references(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    manifest = _dataset(
        tmp_path,
        [
            {"seconds": 6.5, "speaker_id": "m1", "gender": "male"},
            {"seconds": 4.0, "speaker_id": "m1", "gender": "male"},
            {"seconds": 7.2, "speaker_id": "f1", "gender": "female"},
            {"seconds": 3.0, "speaker_id": "f1", "gender": "female"},
            {"seconds": 5.0, "speaker_id": "f2", "gender": "female", "quality": "B"},
            {"seconds": 4.0, "speaker_id": "f2", "gender": "female", "text": TEXT + " ڨ"},
            {"seconds": 0.5, "speaker_id": "f2", "gender": "female"},
        ],
    )
    out = tmp_path / "data"
    report = build_training_set(
        manifest, manifest.parent, out, _vocab(tmp_path), require_consent=False, reference_count=2
    )
    assert report.clips_train == 2
    assert report.excluded == {
        "quality_B": 1,
        "character_not_in_vocab": 1,
        "validator:bad_duration+text_audio_mismatch": 1,
    }
    assert report.unknown_characters == {"ڨ": 1}
    assert sorted(r["gender"] for r in report.references) == ["female", "male"]
    assert {r["seconds"] for r in report.references} == {6.5, 7.2}

    from datasets import Dataset

    table = Dataset.from_file(str(out / "raw.arrow"))
    assert table["text"] == [TEXT, TEXT] and all(Path(p).is_absolute() for p in table["audio_path"])
    assert json.loads((out / "duration.json").read_text())["duration"] == pytest.approx([4.0, 3.0])
    assert (out / "vocab.txt").read_text(encoding="utf-8") == (tmp_path / "vocab.txt").read_text(
        encoding="utf-8"
    )
    info = json.loads((out / "dataset_info.json").read_text(encoding="utf-8"))
    assert info["clips_train"] == 2 and info["consent_checked"] is False


def test_build_training_set_requires_consent_by_default(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    manifest = _dataset(tmp_path, [{"seconds": 4.0, "speaker_id": "m1", "gender": "male"}])
    with pytest.raises(ValueError, match="no_consent"):
        build_training_set(manifest, manifest.parent, tmp_path / "data", _vocab(tmp_path), reference_count=0)


def test_pack_keeps_only_accepted_clips(tmp_path: Path) -> None:
    manifest = _dataset(
        tmp_path,
        [
            {"seconds": 4.0, "speaker_id": "m1", "gender": "male", "notes": "ad 123"},
            {"seconds": 4.0, "speaker_id": "m1", "gender": "male", "text": "السعر 2500"},
        ],
    )
    summary = pack(manifest, manifest.parent, tmp_path / "pack.zip", require_consent=False)
    assert summary["packed"] == 1
    with zipfile.ZipFile(tmp_path / "pack.zip") as archive:
        assert sorted(archive.namelist()) == ["audio/clip_0.wav", "manifest.csv", "validation_summary.json"]
        rows = list(csv.DictReader(archive.read("manifest.csv").decode("utf-8").splitlines()))
    assert rows[0]["audio_file"] == "audio/clip_0.wav" and rows[0]["notes"] == "ad 123"


def test_list_versions_orders_by_update(tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    for name in ("model_1000.safetensors", "model_500.safetensors", "model_last.pt", "model_x.safetensors"):
        (exports / name).write_bytes(b"")
    versions = list_versions(tmp_path, tmp_path / "orig.safetensors")
    assert [v[0] for v in versions] == ["original", "update_000500", "update_001000"]


def test_estimate_scales_with_epochs() -> None:
    result = estimate({"batches_per_epoch": 150, "seconds_per_update": 1.2}, epochs=40, grad_accum=2)
    assert result == {"epochs": 40, "updates_total": 3000, "hours_estimated": 2.0}


def test_export_matches_release_layout(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from training.finetune.model import model_weights, read_ema_state, save_ema

    state = {"initted": torch.tensor(True), "step": torch.tensor(7), "ema_model.w": torch.ones(2, 2)}
    path = save_ema(state, tmp_path / "exports" / "model_7.safetensors", dtype="float16")
    loaded = read_ema_state(path)
    assert loaded["ema_model.w"].dtype == torch.float16 and loaded["step"].item() == 7
    assert list(model_weights(loaded)) == ["w"]
    assert not list((tmp_path / "exports").glob("*.partial"))


@pytest.mark.skipif(
    not os.environ.get("HABIBI_CHECKPOINT"), reason="set HABIBI_CHECKPOINT to the original weights"
)
def test_architecture_loads_the_original_weights() -> None:
    from training.finetune.model import build_model, model_weights, read_ema_state

    checkpoint = Path(os.environ["HABIBI_CHECKPOINT"])
    model = build_model(checkpoint.with_name("vocab.txt"))
    model.load_state_dict(model_weights(read_ema_state(checkpoint)))
