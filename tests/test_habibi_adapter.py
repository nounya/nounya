"""Adapter tests. The real-model test only runs when HABIBI_CHECKPOINT, HABIBI_VOCAB,
HABIBI_REF_AUDIO and HABIBI_REF_TEXT point at local files."""

import os
from pathlib import Path

import pytest

from ai_engine.evaluation import load_testset
from ai_engine.habibi_adapter import HabibiConfig, HabibiEngine
from ai_engine.inference import ReferenceVoice, SynthesisRequest


def test_capabilities_do_not_overclaim() -> None:
    caps = HabibiEngine().capabilities
    assert caps.sample_rate == 24_000 and caps.zero_shot_cloning and caps.speed_control
    assert not (caps.emotion_control or caps.pitch_control or caps.pause_control or caps.phoneme_input)


def test_original_checkpoint_is_pinned() -> None:
    config = HabibiConfig()
    assert len(config.revision) == 40
    assert config.variant == "Specialized/ALG"


def test_partial_checkpoint_override_is_rejected(tmp_path: Path) -> None:
    engine = HabibiEngine(HabibiConfig(checkpoint_path=tmp_path / "model.safetensors"))
    with pytest.raises(ValueError):
        engine._resolve_files()


def test_unsupported_characters_need_a_loaded_vocab() -> None:
    engine = HabibiEngine()
    with pytest.raises(RuntimeError):
        engine.unsupported_characters("مرحبا")
    engine._vocab = frozenset("مرحبا ")
    assert engine.unsupported_characters("مرحبا 3") == {"3"}


def test_testset_ids_are_unique() -> None:
    items = load_testset()
    assert len(items) >= 16
    assert len({i.id for i in items}) == len(items)


_ENV = ["HABIBI_CHECKPOINT", "HABIBI_VOCAB", "HABIBI_REF_AUDIO", "HABIBI_REF_TEXT"]


@pytest.mark.skipif(not all(os.environ.get(k) for k in _ENV), reason="real model files not configured")
def test_real_synthesis_is_reproducible_for_a_seed() -> None:
    pytest.importorskip("torch")
    engine = HabibiEngine(
        HabibiConfig(
            checkpoint_path=Path(os.environ["HABIBI_CHECKPOINT"]),
            vocab_path=Path(os.environ["HABIBI_VOCAB"]),
            nfe_step=8,
        )
    )
    reference = ReferenceVoice(
        audio_path=Path(os.environ["HABIBI_REF_AUDIO"]), transcript=os.environ["HABIBI_REF_TEXT"]
    )
    request = SynthesisRequest(text="السعر غير ألفين وخمسمية دينار", reference=reference, seed=7)
    first, second = engine.synthesize(request), engine.synthesize(request)
    assert first.sample_rate == 24_000 and first.duration_seconds > 1.0
    assert (first.audio == second.audio).all()
    with pytest.raises(ValueError):
        engine.synthesize(SynthesisRequest(text="price 2500", reference=reference))
