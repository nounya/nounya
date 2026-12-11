"""Fine-tune Habibi-TTS ALG on our clips with the official F5-TTS trainer.

    python -m training.finetune.train --data DATA_DIR --pretrained model_100000.safetensors \
        --run RUN_DIR --batch-frames 6000 --epochs 40

* The pretrained file is copied into ``RUN_DIR`` and never written to.
* ``RUN_DIR/model_last.pt`` (weights + optimizer) is rewritten every ``--save-every``
  updates; running the same command again resumes from it.
* Every ``--save-every`` updates the EMA weights are also exported to
  ``RUN_DIR/exports/model_<update>.safetensors``: every version is kept and loads
  directly into ``HabibiEngine``.
* Loss and learning rate go to ``RUN_DIR/train_log.jsonl``.

Recipe from the Habibi authors (GitHub issue #2): F5-TTS trainer, character tokenizer,
the original ``vocab.txt``, learning rate 7.5e-5, full fine-tuning.

To continue on more data later, build the new data folder from *all* clips and start a
new run with ``--pretrained`` pointing at the best export of the previous run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .dataset import file_sha256
from .model import architecture, build_model, save_ema

# Settings that change the learning-rate schedule or the batches: a run cannot be
# resumed with different values.
_FIXED_ON_RESUME = ("learning_rate", "batch_frames", "max_samples", "grad_accum", "epochs", "warmup_updates")


@dataclass
class TrainSettings:
    data_dir: Path
    pretrained: Path
    run_dir: Path
    learning_rate: float = 7.5e-5
    batch_frames: int = 6000
    max_samples: int = 64
    grad_accum: int = 1
    epochs: int = 40
    warmup_updates: int = 300
    save_every: int = 500
    precision: str = "auto"
    bnb_optimizer: bool = False
    checkpoint_activations: bool = False
    num_workers: int = 2
    export_dtype: str = "float16"
    log_every: int = 10

    def to_json(self) -> dict[str, Any]:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


def resolve_precision(precision: str) -> str:
    if precision != "auto":
        return precision
    import torch

    if not torch.cuda.is_available():
        return "no"
    # bf16 needs Ampere or newer (A100, L4, H100); T4 uses fp16.
    return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"


def prepare_run_dir(settings: TrainSettings) -> dict[str, Any]:
    """Create the run folder, copy the starting weights in, and record the settings."""
    run = settings.run_dir
    run.mkdir(parents=True, exist_ok=True)
    config_path = run / "run_config.json"
    if config_path.exists():
        recorded = json.loads(config_path.read_text(encoding="utf-8"))
        current = settings.to_json()
        changed = [k for k in _FIXED_ON_RESUME if recorded["settings"].get(k) != current[k]]
        if changed and (run / "model_last.pt").exists():
            raise ValueError(
                f"{run} was started with different {', '.join(changed)}; use the same values or a new --run folder"
            )
        return dict(recorded)

    if not settings.pretrained.is_file():
        raise FileNotFoundError(settings.pretrained)
    if any(p.name.startswith("pretrained_") for p in run.iterdir()):
        raise ValueError(f"{run} already holds starting weights but no run_config.json")
    target = run / f"pretrained_{settings.pretrained.name}"
    shutil.copyfile(settings.pretrained, target)
    info_path = settings.data_dir / "dataset_info.json"
    recorded = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings": settings.to_json(),
        "pretrained_sha256": file_sha256(target),
        "vocab_sha256": file_sha256(settings.data_dir / "vocab.txt"),
        "dataset": json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else None,
    }
    config_path.write_text(json.dumps(recorded, ensure_ascii=False, indent=2), encoding="utf-8")
    return recorded


def _trainer_class() -> type:
    from f5_tts.model import Trainer

    class StudioTrainer(Trainer):  # type: ignore[misc,valid-type]
        """Upstream trainer that also exports every saved version and logs the loss."""

        def __init__(
            self, *args: Any, export_dir: Path, export_dtype: str, log_path: Path, log_every: int, **kw: Any
        ):
            super().__init__(*args, **kw)
            self.export_dir = export_dir
            self.export_dtype = export_dtype
            self.last_update = 0
            original_log = self.accelerator.log
            last_logged = [-1]

            def log(values: dict[str, Any], step: int | None = None, **kwargs: Any) -> Any:
                if self.is_main and step is not None and step % log_every == 0 and step != last_logged[0]:
                    last_logged[0] = step
                    entry = {"update": step, "time": round(time.time(), 1)} | {
                        k: float(v) for k, v in values.items()
                    }
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry) + "\n")
                return original_log(values, step=step, **kwargs)

            self.accelerator.log = log

        def save_checkpoint(self, update: int, last: bool = False) -> None:
            super().save_checkpoint(update, last=last)
            if not self.is_main:
                return
            if last:
                self.last_update = update
            else:
                self.export(update)

        def export(self, update: int) -> Path:
            path = self.export_dir / f"model_{update}.safetensors"
            if not path.exists():
                save_ema(self.ema_model.state_dict(), path, dtype=self.export_dtype)
                print(f"exported {path}", flush=True)
            return path

    return StudioTrainer


def run(settings: TrainSettings) -> Path:
    from .torch_data import load_training_set

    if settings.num_workers < 1:
        raise ValueError("num_workers must be at least 1 (the upstream data loader keeps workers alive)")
    prepare_run_dir(settings)
    precision = resolve_precision(settings.precision)
    _, mel = architecture()
    model = build_model(
        settings.data_dir / "vocab.txt", checkpoint_activations=settings.checkpoint_activations
    )
    dataset = load_training_set(settings.data_dir, mel)
    exports = settings.run_dir / "exports"
    trainer = _trainer_class()(
        model,
        epochs=settings.epochs,
        learning_rate=settings.learning_rate,
        num_warmup_updates=settings.warmup_updates,
        save_per_updates=settings.save_every,
        # Full intermediate checkpoints hold the optimizer (about 4x the weights): only
        # model_last.pt is kept for resuming, every version is kept as an export.
        keep_last_n_checkpoints=0,
        checkpoint_path=str(settings.run_dir),
        batch_size_per_gpu=settings.batch_frames,
        batch_size_type="frame",
        max_samples=settings.max_samples,
        grad_accumulation_steps=settings.grad_accum,
        max_grad_norm=1.0,
        logger=None,
        last_per_updates=settings.save_every,
        accelerate_kwargs={"mixed_precision": precision},
        bnb_optimizer=settings.bnb_optimizer,
        mel_spec_type=mel["mel_spec_type"],
        export_dir=exports,
        export_dtype=settings.export_dtype,
        log_path=settings.run_dir / "train_log.jsonl",
        log_every=settings.log_every,
    )
    print(f"precision {precision}, {len(dataset)} clips, run folder {settings.run_dir}", flush=True)
    trainer.train(dataset, num_workers=settings.num_workers, resumable_with_seed=666)
    if trainer.last_update:
        trainer.export(trainer.last_update)
    return exports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="folder written by training.finetune.dataset"
    )
    parser.add_argument(
        "--pretrained", type=Path, required=True, help="starting weights (.safetensors or .pt)"
    )
    parser.add_argument("--run", type=Path, required=True, help="run folder (resumes if it exists)")
    defaults = TrainSettings(Path(), Path(), Path())
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument(
        "--batch-frames", type=int, default=defaults.batch_frames, help="mel frames per batch"
    )
    parser.add_argument("--max-samples", type=int, default=defaults.max_samples)
    parser.add_argument("--grad-accum", type=int, default=defaults.grad_accum)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--warmup", type=int, default=defaults.warmup_updates)
    parser.add_argument("--save-every", type=int, default=defaults.save_every)
    parser.add_argument("--precision", choices=["auto", "no", "fp16", "bf16"], default="auto")
    parser.add_argument("--bnb", action="store_true", help="8-bit AdamW (less memory, needs bitsandbytes)")
    parser.add_argument("--checkpoint-activations", action="store_true", help="less memory, slower")
    parser.add_argument("--workers", type=int, default=defaults.num_workers)
    parser.add_argument(
        "--export-dtype", choices=["float16", "float32", "bfloat16"], default=defaults.export_dtype
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = TrainSettings(
        data_dir=args.data,
        pretrained=args.pretrained,
        run_dir=args.run,
        learning_rate=args.lr,
        batch_frames=args.batch_frames,
        max_samples=args.max_samples,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        warmup_updates=args.warmup,
        save_every=args.save_every,
        precision=args.precision,
        bnb_optimizer=args.bnb,
        checkpoint_activations=args.checkpoint_activations,
        num_workers=args.workers,
        export_dtype=args.export_dtype,
    )
    exports = run(settings)
    print(f"done. versions in {exports}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
