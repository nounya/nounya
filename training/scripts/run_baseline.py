"""Baseline inference: run the fixed Algerian ad test set through a checkpoint.

Used for Phase 2 (the untouched original model) and reused after every fine-tune so
versions are compared on identical texts, reference voice and seed.

    python training/scripts/run_baseline.py --out storage/baseline/original \
        --ref-audio path/to/reference.wav --ref-text "exact transcript"

Texts containing Latin words are generated twice when ``--latin both`` is set: once
transliterated to Arabic letters and once left as written, to settle by ear which
strategy the model pronounces better.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path
from typing import Literal

import soundfile as sf

from ai_engine.evaluation import load_testset
from ai_engine.habibi_adapter import HabibiConfig, HabibiEngine
from ai_engine.inference import ReferenceVoice, SynthesisRequest
from ai_engine.inference.assembler import assemble
from ai_engine.text_processing import AlgerianTextNormalizer, NormalizerConfig, segment_text

LatinStrategy = Literal["transliterate", "keep"]
_LATIN = re.compile(r"[A-Za-zÀ-ÿ]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ref-audio", type=Path, required=True)
    parser.add_argument("--ref-text", required=True)
    parser.add_argument("--ids", nargs="*", help="only these test ids")
    parser.add_argument("--dialect", default="alg_standard")
    parser.add_argument("--latin", choices=["transliterate", "keep", "both"], default="both")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--nfe", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--vocab", type=Path, default=None)
    parser.add_argument("--model-version", default="habibi-alg-original-100k")
    args = parser.parse_args()

    engine = HabibiEngine(
        HabibiConfig(
            checkpoint_path=args.checkpoint,
            vocab_path=args.vocab,
            device=args.device,
            nfe_step=args.nfe,
            model_version=args.model_version,
        )
    )
    started = time.perf_counter()
    engine.load()
    load_seconds = time.perf_counter() - started
    reference = ReferenceVoice(audio_path=args.ref_audio, transcript=args.ref_text)
    limit = engine.max_text_bytes(reference)
    args.out.mkdir(parents=True, exist_ok=True)

    items = [i for i in load_testset() if not args.ids or i.id in args.ids]
    rows = []
    for item in items:
        strategies: list[LatinStrategy] = ["transliterate", "keep"] if args.latin == "both" else [args.latin]
        if not _LATIN.search(item.text):
            strategies = strategies[:1]
        for strategy in strategies:
            normalizer = AlgerianTextNormalizer(
                NormalizerConfig(dialect=args.dialect, latin_strategy=strategy)
            )
            normalized = normalizer.normalize(item.text)
            segments = segment_text(normalized.text, max_bytes=limit)
            results = [
                engine.synthesize(SynthesisRequest(text=s.text, reference=reference, seed=args.seed))
                for s in segments
            ]
            audio = assemble(
                [r.audio for r in results], [s.boundary for s in segments], results[0].sample_rate
            )
            name = f"{item.id}__{args.dialect}__{strategy}.wav"
            sf.write(args.out / name, audio, results[0].sample_rate, subtype="PCM_16")
            generation = sum(r.generation_seconds for r in results)
            speech = sum(r.duration_seconds for r in results)
            vram = [r.peak_vram_mb for r in results if r.peak_vram_mb is not None]
            row = {
                "id": item.id,
                "category": item.category,
                "latin_strategy": strategy,
                "dialect": args.dialect,
                "input": item.text,
                "spoken_text": normalized.text,
                "needs_review": [c.model_dump() for c in normalized.needs_review],
                "warnings": normalized.warnings,
                "segments": len(segments),
                "audio_seconds": round(len(audio) / results[0].sample_rate, 3),
                "generation_seconds": round(generation, 3),
                "real_time_factor": round(generation / speech, 4),
                "time_to_first_audio": round(results[0].generation_seconds, 3),
                "peak_vram_mb": round(max(vram), 1) if vram else None,
                "seed": args.seed,
                "file": name,
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    with (args.out / "results.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    import torch

    vram_all = [r["peak_vram_mb"] for r in rows if r["peak_vram_mb"] is not None]
    summary = {
        "model_version": engine.model_version,
        "checkpoint_sha256": engine.checkpoint_sha256,
        "device": engine.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "nfe_step": args.nfe,
        "reference_audio": args.ref_audio.name,
        "model_load_seconds": round(load_seconds, 2),
        "items": len(rows),
        "mean_real_time_factor": round(sum(r["real_time_factor"] for r in rows) / len(rows), 4)
        if rows
        else None,
        "max_peak_vram_mb": max(vram_all) if vram_all else None,
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
