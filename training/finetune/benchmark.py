"""Measure training speed and memory on this GPU before paying for a full run.

    python -m training.finetune.benchmark --data DATA_DIR --pretrained model_100000.safetensors \
        --batch-frames 3000,6000,12000 --epochs 40

For each batch size (smallest first) it runs a few real training updates on the
largest batches of the dataset, then reports seconds per update, peak GPU memory and
the time a full run would take. It stops at the first size that does not fit.
Nothing is saved.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from .model import architecture, build_model, model_weights, read_ema_state
from .train import resolve_precision


def _measure(
    data_dir: Path,
    pretrained: Path,
    *,
    batch_frames: int,
    max_samples: int,
    precision: str,
    checkpoint_activations: bool,
    bnb_optimizer: bool,
    updates: int,
    warmup: int,
) -> dict[str, Any]:
    import torch
    from accelerate import Accelerator
    from ema_pytorch import EMA
    from f5_tts.model.dataset import DynamicBatchSampler, collate_fn
    from torch.utils.data import SequentialSampler

    from .torch_data import load_training_set

    _, mel = architecture()
    dataset = load_training_set(data_dir, mel)
    sampler = DynamicBatchSampler(
        SequentialSampler(dataset), batch_frames, max_samples=max_samples, random_seed=0, drop_residual=False
    )
    batches = list(sampler)
    if not batches:
        raise ValueError(f"no clip fits in {batch_frames} frames")
    # The fullest batches: the memory figure is then an upper bound.
    batches.sort(key=lambda b: -sum(dataset.get_frame_len(i) for i in b))
    chosen = [batches[i % len(batches)] for i in range(warmup + updates)]

    accelerator = Accelerator(mixed_precision=precision)
    model = build_model(data_dir / "vocab.txt", checkpoint_activations=checkpoint_activations)
    model.load_state_dict(model_weights(read_ema_state(pretrained)))
    if bnb_optimizer:
        import bitsandbytes as bnb

        optimizer: Any = bnb.optim.AdamW8bit(model.parameters(), lr=1e-6)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6)
    model, optimizer = accelerator.prepare(model, optimizer)
    ema = EMA(accelerator.unwrap_model(model), include_online_model=False).to(accelerator.device)
    cuda = accelerator.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    timings: list[float] = []
    audio_seconds: list[float] = []
    model.train()
    for index, batch_ids in enumerate(chosen):
        batch = collate_fn([dataset[i] for i in batch_ids])
        started = time.perf_counter()
        loss, _, _ = model(
            batch["mel"].permute(0, 2, 1).to(accelerator.device),
            text=batch["text"],
            lens=batch["mel_lengths"].to(accelerator.device),
        )
        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        ema.update()
        if cuda:
            torch.cuda.synchronize()
        if index >= warmup:
            timings.append(time.perf_counter() - started)
            audio_seconds.append(
                float(batch["mel_lengths"].sum()) * mel["hop_length"] / mel["target_sample_rate"]
            )

    result = {
        "batch_frames": batch_frames,
        "precision": precision,
        "seconds_per_update": round(statistics.median(timings), 3),
        "audio_seconds_per_update": round(statistics.mean(audio_seconds), 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        if cuda
        else None,
        "batches_per_epoch": len(batches),
        "dataset_hours": round(sum(dataset.durations) / 3600, 3),
    }
    del model, optimizer, ema, accelerator
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return result


def estimate(result: dict[str, Any], *, epochs: int, grad_accum: int = 1) -> dict[str, Any]:
    """Full-run duration from a measurement (the fullest batches make it slightly pessimistic)."""
    updates_per_epoch = math.ceil(result["batches_per_epoch"] / grad_accum)
    hours = result["batches_per_epoch"] * epochs * result["seconds_per_update"] / 3600
    return {"epochs": epochs, "updates_total": updates_per_epoch * epochs, "hours_estimated": round(hours, 2)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--batch-frames", default="3000,6000,12000", help="comma separated sizes to try")
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=40, help="for the duration estimate")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--precision", choices=["auto", "no", "fp16", "bf16"], default="auto")
    parser.add_argument("--bnb", action="store_true")
    parser.add_argument("--checkpoint-activations", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="write the results as JSON")
    args = parser.parse_args(argv)

    import torch

    precision = resolve_precision(args.precision)
    results: list[dict[str, Any]] = []
    for size in sorted(int(s) for s in args.batch_frames.split(",") if s.strip()):
        try:
            measured = _measure(
                args.data,
                args.pretrained,
                batch_frames=size,
                max_samples=args.max_samples,
                precision=precision,
                checkpoint_activations=args.checkpoint_activations,
                bnb_optimizer=args.bnb,
                updates=args.updates,
                warmup=args.warmup,
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            results.append({"batch_frames": size, "out_of_memory": True})
            print(json.dumps(results[-1]), flush=True)
            break
        measured |= estimate(measured, epochs=args.epochs, grad_accum=args.grad_accum)
        results.append(measured)
        print(json.dumps(measured), flush=True)

    fitting = [
        r
        for r in results
        if not r.get("out_of_memory")
        and (r["peak_memory_gb"] is None or r["peak_memory_gb"] < 0.85 * r["total_memory_gb"])
    ]
    recommended = max(fitting, key=lambda r: r["batch_frames"]) if fitting else None
    summary = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "results": results,
               "recommended_batch_frames": recommended["batch_frames"] if recommended else None}  # fmt: skip
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
