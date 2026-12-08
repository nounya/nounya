"""Command line of the ads collection tool.

python -m data_collection collect --target 5000      Facebook ads shown in Algeria -> audio
python -m data_collection extract VIDEOS --out AUDIO  any folder of videos -> audio only
python -m data_collection stats | export | reclassify
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .audio import AudioError, ExtractResult, NoAudioError, audio_from_url, extract_folder, require_ffmpeg
from .classify import DEFAULT_BLOCKED_PAGES, classify_ad
from .meta_ad_library import DEFAULT_KEYWORDS, CollectorConfig, MetaAdLibraryCollector, RateLimitedError
from .store import AdRecord, AdStore

MAX_WORKERS = 8


def _lines(path: Path | None) -> list[str]:
    if path is None:
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _save_audio(store: AdStore, out: Path, *, include_unknown: bool, wav_rate: int, workers: int = 4) -> int:
    """Download every accepted ad that has no audio yet. Returns how many clips were saved.

    Several videos are downloaded at once; this only touches the video files, not the
    browsing of the Ad Library. The database is updated from this thread alone.
    """
    rows = store.pending(include_unknown=include_unknown)
    if not rows:
        return 0
    saved = 0
    with ThreadPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS))) as pool:
        jobs = {
            pool.submit(
                audio_from_url, row["video_url"], out / "audio", row["ad_id"], wav_rate=wav_rate
            ): row["ad_id"]
            for row in rows
        }
        for job in as_completed(jobs):
            ad_id = jobs[job]
            try:
                result = job.result()
            except NoAudioError:
                store.mark(ad_id, "no_audio")
                continue
            except (AudioError, OSError) as error:
                store.mark(ad_id, "failed", str(error))
                continue
            if store.sha_exists(result.sha256):
                # Same sound track as an ad already saved (a creative reused by another ad).
                result.original.unlink(missing_ok=True)
                result.wav.unlink(missing_ok=True)
                store.mark(ad_id, "duplicate")
                continue
            store.mark_done(
                ad_id,
                original=str(result.original.relative_to(out)),
                wav=str(result.wav.relative_to(out)),
                duration=result.info.duration,
                sample_rate=result.info.sample_rate,
                sha256=result.sha256,
            )
            saved += 1
    return saved


def _collect(args: argparse.Namespace) -> int:
    require_ffmpeg()
    out: Path = args.out
    store = AdStore(out / "ads.sqlite")
    queries = _lines(args.keywords_file) or DEFAULT_KEYWORDS
    blocked = [*DEFAULT_BLOCKED_PAGES, *_lines(args.block_pages)]
    config = CollectorConfig(
        headless=args.headless,
        max_ads_per_query=args.max_per_query,
        channel=args.browser_channel,
        executable_path=args.browser_path,
        active_only=not args.include_inactive,
        dump_dir=out / "raw" if args.dump_raw else None,
    )

    def on_ads(query: str, records: list[AdRecord]) -> bool:
        kept = 0
        for record in records:
            result = classify_ad(record.searchable_text, record.page_name, blocked_pages=blocked)
            if store.add(record, result) and result.origin == "algerian":
                kept += 1
        saved = 0
        if not args.no_download:
            saved = _save_audio(
                store, out, include_unknown=args.include_unknown, wav_rate=args.wav_rate, workers=args.workers
            )
        total = store.count_done()
        print(
            f"[{query}] seen {len(records)}, algerian {kept}, audio saved {saved} (total {total})", flush=True
        )
        return total < args.target

    try:
        MetaAdLibraryCollector(config).run(queries, on_ads)
    except RateLimitedError as error:
        print(f"Facebook answered 'rate limit' during [{error}]. Stopping; run again later to continue.")
        return 2
    finally:
        print(json.dumps(store.stats(), ensure_ascii=False, indent=2))
        store.close()
    return 0


def _extract(args: argparse.Namespace) -> int:
    results = extract_folder(args.videos, args.out, wav_rate=args.wav_rate)
    done = [r for _, r in results if isinstance(r, ExtractResult)]
    for video, result in results:
        if not isinstance(result, ExtractResult):
            print(f"skipped {video.name}: {result}")
    minutes = sum(r.info.duration for r in done) / 60
    print(f"{len(done)} of {len(results)} videos -> audio ({minutes:.1f} minutes) in {args.out}")
    return 0


def _stats(args: argparse.Namespace) -> int:
    store = AdStore(args.out / "ads.sqlite")
    print(json.dumps(store.stats(), ensure_ascii=False, indent=2))
    return 0


def _export(args: argparse.Namespace) -> int:
    store = AdStore(args.out / "ads.sqlite")
    target = args.csv or args.out / "ads.csv"
    print(f"{store.export_csv(target, only_done=not args.all)} rows -> {target}")
    return 0


def _reclassify(args: argparse.Namespace) -> int:
    store = AdStore(args.out / "ads.sqlite")
    blocked = [*DEFAULT_BLOCKED_PAGES, *_lines(args.block_pages)]
    for row in store.all_rows():
        text = "\n".join(part for part in (row["title"], row["text"], row["link_url"]) if part)
        store.reclassify(row["ad_id"], classify_ad(text, row["page_name"] or "", blocked_pages=blocked))
    print(json.dumps(store.stats()["origin"], ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="data_collection", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--out", type=Path, default=Path("storage/ads"), help="collection folder")

    collect = sub.add_parser("collect", help="collect Algerian video ads from the Meta Ad Library")
    common(collect)
    collect.add_argument("--target", type=int, default=5000, help="stop after this many audio clips")
    collect.add_argument("--max-per-query", type=int, default=400, help="ads read per search word")
    collect.add_argument(
        "--keywords-file", type=Path, help="one search word per line (default: built-in list)"
    )
    collect.add_argument("--block-pages", type=Path, help="advertiser names to always reject, one per line")
    collect.add_argument(
        "--include-unknown", action="store_true", help="also download ads with no Algerian evidence"
    )
    collect.add_argument(
        "--include-inactive", action="store_true", help="also search ads that stopped running"
    )
    collect.add_argument("--no-download", action="store_true", help="only list and classify, no audio")
    collect.add_argument("--headless", action="store_true", help="do not show the browser window")
    collect.add_argument("--browser-channel", default=None, help='"chrome" to use the installed Chrome')
    collect.add_argument("--browser-path", default=None, help="path of a Chromium/Chrome executable")
    collect.add_argument("--dump-raw", action="store_true", help="keep the raw answers (for debugging)")
    collect.add_argument("--wav-rate", type=int, default=24_000)
    collect.add_argument(
        "--workers", type=int, default=4, help=f"videos downloaded at once (1-{MAX_WORKERS})"
    )
    collect.set_defaults(func=_collect)

    extract = sub.add_parser("extract", help="keep only the audio of every video in a folder")
    extract.add_argument("videos", type=Path)
    extract.add_argument("--out", type=Path, required=True)
    extract.add_argument("--wav-rate", type=int, default=24_000)
    extract.set_defaults(func=_extract)

    stats = sub.add_parser("stats", help="what has been collected so far")
    common(stats)
    stats.set_defaults(func=_stats)

    export = sub.add_parser("export", help="write the ads table as CSV (opens in Excel)")
    common(export)
    export.add_argument("--csv", type=Path)
    export.add_argument("--all", action="store_true", help="include rejected ads too")
    export.set_defaults(func=_export)

    reclassify = sub.add_parser("reclassify", help="apply the text filter again to stored ads")
    common(reclassify)
    reclassify.add_argument("--block-pages", type=Path)
    reclassify.set_defaults(func=_reclassify)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
