"""Check a labelled dataset before training.

python -m training.dataset.validate manifest.csv --audio-root wavs/ \
    --report report.json --export metadata.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .manifest import export_f5_metadata, validate_manifest, write_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None, help="write the full per-clip report here")
    parser.add_argument(
        "--export", type=Path, default=None, help="write accepted clips as F5-TTS metadata.csv"
    )
    parser.add_argument("--no-consent-check", action="store_true", help="internal experiments only")
    args = parser.parse_args()

    audio_root = args.audio_root or args.manifest.parent
    report = validate_manifest(args.manifest, audio_root, require_consent=not args.no_consent_check)
    print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
    for clip in report.clips:
        for issue in clip.issues:
            print(f"row {clip.row} [{issue.level}] {clip.audio_file}: {issue.code} - {issue.message}")
    if args.report:
        write_report(report, args.report)
    if args.export:
        count = export_f5_metadata(report, audio_root, args.export)
        print(f"exported {count} accepted clips to {args.export}")


if __name__ == "__main__":
    main()
