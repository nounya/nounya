"""Pack the accepted clips into one zip to upload to Google Drive.

Run on the computer that holds the audio:

    python -m training.finetune.pack manifest.csv --audio-root clips/ --out train_pack.zip

Only clips that pass the validator go in. The zip holds ``manifest.csv`` (same columns,
paths relative to the zip), ``audio/...`` and ``validation_summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path, PurePosixPath

from training.dataset.manifest import read_manifest, validate_manifest


def pack(
    manifest: Path, audio_root: Path, out_zip: Path, *, require_consent: bool = True
) -> dict[str, object]:
    report = validate_manifest(manifest, audio_root, require_consent=require_consent)
    accepted = {c.row for c in report.accepted}
    rows = read_manifest(manifest)
    columns = list(rows[0].keys()) if rows else []
    kept: list[dict[str, str]] = []
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as archive:
        for row_number, row in enumerate(rows, start=2):
            if row_number not in accepted:
                continue
            relative = PurePosixPath("audio") / PurePosixPath(*Path(row["audio_file"]).parts)
            archive.write(audio_root / row["audio_file"], str(relative))
            kept.append({**row, "audio_file": str(relative)})
        lines: list[str] = []

        class _Sink:
            def write(self, text: str) -> int:
                lines.append(text)
                return len(text)

        writer = csv.DictWriter(_Sink(), fieldnames=columns)
        writer.writeheader()
        writer.writerows(kept)
        archive.writestr("manifest.csv", "".join(lines).encode("utf-8"))
        summary = report.summary() | {"consent_checked": require_consent, "packed": len(kept)}
        archive.writestr("validation_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-consent-check", action="store_true", help="internal experiments only")
    args = parser.parse_args(argv)
    summary = pack(
        args.manifest,
        args.audio_root or args.manifest.parent,
        args.out,
        require_consent=not args.no_consent_check,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"{summary['packed']} clips -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
