"""Generate the fixed Algerian ad test set with one engine and one reference voice.

Shared by the baseline script and by checkpoint evaluation, so every model version is
compared on identical texts, reference and seed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import soundfile as sf

from ai_engine.evaluation import TestItem
from ai_engine.inference import ReferenceVoice, SynthesisRequest, TTSEngine
from ai_engine.inference.assembler import assemble
from ai_engine.text_processing import AlgerianTextNormalizer, NormalizerConfig, segment_text

LatinChoice = Literal["transliterate", "keep", "both"]
_LATIN = re.compile(r"[A-Za-zÀ-ÿ]")


def run_testset(
    engine: TTSEngine,
    reference: ReferenceVoice,
    items: list[TestItem],
    out_dir: Path,
    *,
    dialect: str = "alg_standard",
    latin: LatinChoice = "transliterate",
    seed: int = 1234,
) -> list[dict[str, Any]]:
    """Write one WAV per test item (and per Latin strategy) plus ``results.jsonl``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = engine.max_text_bytes(reference)
    rows: list[dict[str, Any]] = []
    for item in items:
        strategies: list[Literal["transliterate", "keep"]] = (
            ["transliterate", "keep"] if latin == "both" else [latin]
        )
        if not _LATIN.search(item.text):
            strategies = strategies[:1]
        for strategy in strategies:
            normalizer = AlgerianTextNormalizer(NormalizerConfig(dialect=dialect, latin_strategy=strategy))  # type: ignore[arg-type]
            normalized = normalizer.normalize(item.text)
            segments = segment_text(normalized.text, max_bytes=limit)
            results = [
                engine.synthesize(SynthesisRequest(text=s.text, reference=reference, seed=seed))
                for s in segments
            ]
            sample_rate = results[0].sample_rate
            audio = assemble([r.audio for r in results], [s.boundary for s in segments], sample_rate)
            name = f"{item.id}__{dialect}__{strategy}.wav"
            sf.write(out_dir / name, audio, sample_rate, subtype="PCM_16")
            generation = sum(r.generation_seconds for r in results)
            speech = sum(r.duration_seconds for r in results)
            vram = [r.peak_vram_mb for r in results if r.peak_vram_mb is not None]
            row = {
                "id": item.id,
                "category": item.category,
                "latin_strategy": strategy,
                "dialect": dialect,
                "input": item.text,
                "spoken_text": normalized.text,
                "needs_review": [c.model_dump() for c in normalized.needs_review],
                "warnings": normalized.warnings,
                "segments": len(segments),
                "audio_seconds": round(len(audio) / sample_rate, 3),
                "generation_seconds": round(generation, 3),
                "real_time_factor": round(generation / speech, 4) if speech else None,
                "time_to_first_audio": round(results[0].generation_seconds, 3),
                "peak_vram_mb": round(max(vram), 1) if vram else None,
                "seed": seed,
                "file": name,
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return rows
