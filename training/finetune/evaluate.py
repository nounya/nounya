"""Generate the fixed test set with every saved version, to compare them by ear.

    python -m training.finetune.evaluate --run RUN_DIR --data DATA_DIR \
        --original model_100000.safetensors --out RUN_DIR/eval

For the original model and each ``RUN_DIR/exports/model_<update>.safetensors`` it
writes ``<out>/<version>/<reference>/<test id>.wav`` with the same texts, the same
held-out reference voices and the same seed. Versions already generated are skipped,
so it can be run again after every training session.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_UPDATE = re.compile(r"model_(\d+)\.safetensors$")


def list_versions(run_dir: Path, original: Path | None) -> list[tuple[str, Path]]:
    """(name, checkpoint) pairs: the original first, then exports by update number."""
    versions = [("original", original)] if original is not None else []
    exports = []
    for path in (run_dir / "exports").glob("model_*.safetensors"):
        match = _UPDATE.search(path.name)
        if match:
            exports.append((int(match.group(1)), path))
    versions += [(f"update_{update:06d}", path) for update, path in sorted(exports)]
    return versions


def evaluate(
    run_dir: Path,
    data_dir: Path,
    out_dir: Path,
    *,
    original: Path | None = None,
    ids: list[str] | None = None,
    reference_names: list[str] | None = None,
    seed: int = 1234,
    nfe: int = 32,
    device: str | None = None,
    latin: str = "transliterate",
) -> list[dict[str, Any]]:
    from ai_engine.evaluation import load_testset
    from ai_engine.habibi_adapter import HabibiConfig, HabibiEngine
    from ai_engine.inference import ReferenceVoice
    from training.testset_runner import run_testset

    references = json.loads((data_dir / "references.json").read_text(encoding="utf-8"))
    if reference_names:
        references = [r for r in references if r["name"] in reference_names]
    if not references:
        raise ValueError("no reference voice: references.json is empty or the names do not match")
    items = [i for i in load_testset() if not ids or i.id in ids]
    index: list[dict[str, Any]] = []
    for name, checkpoint in list_versions(run_dir, original):
        todo = [r for r in references if not (out_dir / name / r["name"] / "results.jsonl").exists()]
        if todo:
            engine = HabibiEngine(
                HabibiConfig(
                    checkpoint_path=checkpoint,
                    vocab_path=data_dir / "vocab.txt",
                    model_version=name,
                    device=device,
                    nfe_step=nfe,
                )
            )
            engine.load()
            for ref in todo:
                voice = ReferenceVoice(audio_path=Path(ref["audio_path"]), transcript=ref["text"])
                run_testset(engine, voice, items, out_dir / name / ref["name"], latin=latin, seed=seed)  # type: ignore[arg-type]
            engine.unload()
        for ref in references:
            index.append({"version": name, "checkpoint": str(checkpoint), "reference": ref["name"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--original", type=Path, default=None, help="original weights, generated as a baseline"
    )
    parser.add_argument("--ids", nargs="*", help="only these test ids")
    parser.add_argument("--references", nargs="*", help="only these reference names")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--nfe", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--latin", choices=["transliterate", "keep", "both"], default="transliterate")
    args = parser.parse_args(argv)
    index = evaluate(
        args.run,
        args.data,
        args.out or args.run / "eval",
        original=args.original,
        ids=args.ids,
        reference_names=args.references,
        seed=args.seed,
        nfe=args.nfe,
        device=args.device,
        latin=args.latin,
    )
    print(f"{len(index)} version x reference sets in {args.out or args.run / 'eval'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
