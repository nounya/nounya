import numpy as np
import pytest

from ai_engine.inference.assembler import PauseProfile, assemble
from ai_engine.text_processing import max_segment_bytes, segment_text
from ai_engine.text_processing.segmenter import utf8_len


def test_sentences_and_arabic_punctuation() -> None:
    segments = segment_text("عرض خاص! واش راك؟ مرحبا بيك.")
    assert [s.text for s in segments] == ["عرض خاص!", "واش راك؟", "مرحبا بيك."]
    assert [s.boundary for s in segments] == ["sentence", "sentence", "end"]


def test_paragraphs() -> None:
    segments = segment_text("الجملة الأولى.\n\nالجملة الثانية.")
    assert [s.boundary for s in segments] == ["paragraph", "end"]


def test_long_sentence_is_split_without_losing_text() -> None:
    text = "الآن تقدر تتحصل على أفضل المنتجات بأسعار ممتازة، والتوصيل متوفر إلى ثمنية وخمسين ولاية!"
    segments = segment_text(text, max_bytes=80)
    assert all(utf8_len(s.text) <= 80 for s in segments)
    assert " ".join(s.text for s in segments) == text
    assert [s.boundary for s in segments][-1] == "end"
    # No one-word stub: an over-long clause is cut into balanced parts.
    assert min(len(s.text.split()) for s in segments) >= 2


def test_empty_text() -> None:
    assert segment_text("  \n ") == []


def test_max_segment_bytes_follows_reference_rate() -> None:
    # 60 bytes spoken in 6 s -> 10 bytes/s, leaving 16 s of the 22 s window.
    assert max_segment_bytes("a" * 60, 6.0) == 160
    assert max_segment_bytes("a" * 60, 6.0, speed=1.5) == 240
    with pytest.raises(ValueError):
        max_segment_bytes("abc", 25.0)


def test_assemble_inserts_pauses_by_boundary() -> None:
    sr = 1000
    waves = [np.ones(500, dtype=np.float32), np.ones(300, dtype=np.float32)]
    pauses = PauseProfile(clause=0.1, sentence=0.4, paragraph=0.8)
    out = assemble(waves, ["sentence", "end"], sr, pauses)
    assert len(out) == 500 + 400 + 300
    assert np.all(out[500:900] == 0)
    # Speech itself is never trimmed; only its edges are faded.
    assert out[250] == 1.0 and out[0] == 0.0


def test_assemble_validates_input() -> None:
    with pytest.raises(ValueError):
        assemble([np.ones(10, dtype=np.float32)], [], 1000)
    assert len(assemble([], [], 1000)) == 0


def test_pause_profile_scaling() -> None:
    assert PauseProfile(sentence=0.4).scaled(0.5).sentence == pytest.approx(0.2)
