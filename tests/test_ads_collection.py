from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from data_collection import audio
from data_collection.classify import classify_ad
from data_collection.cli import _save_audio, main
from data_collection.meta_ad_library import (
    CollectorConfig,
    MetaAdLibraryCollector,
    build_search_url,
    is_rate_limited,
    merge,
    parse_cards,
    parse_html,
    parse_payload,
)
from data_collection.store import AdRecord, AdStore, video_key

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


# ------------------------------------------------------------------ text filter


@pytest.mark.parametrize(
    "text",
    [
        "كريم التبييض الأصلي 🔥 السعر 2500 دج فقط، التوصيل متوفر لـ 58 ولاية والدفع عند الاستلام",
        "Promo! Montre homme 4900 DA, livraison 69 wilayas. Tel: 0555 12 34 56",
        "خاوتي واش راكم، كاين عندنا سبادري جديدة في وهران",
        "للطلب اتصلوا على +213 661 23 45 67",
        "التوصيل لجميع الولايات عبر Yalidine",
        "السعر ٣٥٠٠ دج التوصيل ٥٨ ولاية",
    ],
)
def test_algerian_ads_are_accepted(text: str) -> None:
    assert classify_ad(text).origin == "algerian"


@pytest.mark.parametrize(
    ("text", "page"),
    [
        ("Up to 90% off everything. Free shipping today only!", "Temu"),
        ("ساعة فاخرة بسعر 199 ريال والتوصيل لجميع مدن المملكة", "متجر الرياض"),
        ("التوصيل مجاني في المغرب، الثمن 299 درهم. واتساب +212661234567", "Boutique Casa"),
        ("限时优惠 立即购买", "Shop"),
        ("Download the app and start trading crypto today", "Binance"),
    ],
)
def test_foreign_ads_are_rejected(text: str, page: str) -> None:
    assert classify_ad(text, page).origin == "foreign"


def test_ad_without_evidence_stays_unknown() -> None:
    assert classify_ad("منتج رائع بجودة عالية، اطلبه الآن").origin == "unknown"


def test_blocked_page_wins_over_algerian_words() -> None:
    assert classify_ad("توصيل 58 ولاية", "SHEIN Algeria", blocked_pages=["shein"]).origin == "foreign"


def test_delivery_and_category_fields() -> None:
    result = classify_ad("سماعات بلوتوث أصلية 3200 دج، التوصيل 58 ولاية")
    assert (result.category, result.delivery, result.wilayas_count) == ("electronics", True, 58)
    assert result.delivery_nationwide and result.has_price and not result.has_phone
    local = classify_ad("فستان سهرة 6500 دج التوصيل داخل وهران فقط")
    assert local.category == "fashion" and local.delivery and not local.delivery_nationwide


# ------------------------------------------------------------------ Ad Library answers

_AD = {
    "ad_archive_id": "111222333444",
    "page_id": "987",
    "page_name": "متجر النور",
    "start_date": 1765000000,
    "snapshot": {
        "body": {"text": "خلاط كهربائي 5500 دج توصيل 58 ولاية"},
        "title": "عرض خاص",
        "cta_text": "Shop now",
        "link_url": "https://example.dz/p",
        "videos": [
            {
                "video_hd_url": "https://video.example/v/t42/abc_n.mp4?sig=1",
                "video_sd_url": "https://video.example/v/t42/abc_sd.mp4?sig=1",
            }
        ],
        "cards": [{"body": "خلاط كهربائي 5500 دج توصيل 58 ولاية", "title": "ضمان سنة"}],
    },
}
_PAYLOAD = json.dumps({"data": {"ad_library_main": {"search_results_connection": {"edges": [{"node": {"collated_results": [_AD]}}]}}}})


def test_parse_payload_reads_ads_wherever_they_are_nested() -> None:
    (record,) = parse_payload(_PAYLOAD, "خلاط")
    assert (record.ad_id, record.page_name, record.title, record.query) == ("111222333444", "متجر النور", "عرض خاص", "خلاط")
    assert record.text == "خلاط كهربائي 5500 دج توصيل 58 ولاية\nضمان سنة"
    assert record.video_urls[0].endswith("abc_n.mp4?sig=1") and len(record.video_urls) == 2
    assert record.start_date == 1765000000


def test_parse_payload_handles_streamed_lines_and_garbage() -> None:
    assert len(parse_payload(_PAYLOAD + "\n" + '{"label":"x","data":{}}')) == 1
    assert parse_payload("not json") == []


def test_parse_html_and_rate_limit() -> None:
    html = f'<html><script type="application/json" data-sjs>{_PAYLOAD}</script></html>'
    assert [r.ad_id for r in parse_html(html)] == ["111222333444"]
    assert is_rate_limited('{"errors":[{"message":"Rate limit exceeded","code":1675004}]}')


def test_cards_fill_in_what_the_json_lacks() -> None:
    cards = parse_cards(
        [
            {"src": "https://video.example/v/x_n.mp4", "text": "Active\nLibrary ID: 555666777\nمتجر\nتوصيل 58 ولاية"},
            {"src": "https://video.example/v/y_n.mp4", "text": "معرف المكتبة: 111222333444"},
            {"src": "https://video.example/v/z.mp4", "text": "no id here"},
        ]
    )
    assert [c.ad_id for c in cards] == ["555666777", "111222333444"]
    structured = parse_payload(_PAYLOAD)
    structured[0].video_urls = []
    merged = {r.ad_id: r for r in merge(structured, cards)}
    assert merged["111222333444"].video_urls == ["https://video.example/v/y_n.mp4"]
    assert merged["111222333444"].page_name == "متجر النور" and "555666777" in merged


def test_search_url_targets_algerian_video_ads() -> None:
    url = build_search_url("توصيل")
    assert "country=DZ" in url and "media_type=video" in url and "active_status=active" in url


# ------------------------------------------------------------------ store


def test_store_deduplicates_ads_and_creatives(tmp_path: Path) -> None:
    store = AdStore(tmp_path / "ads.sqlite")
    ok = classify_ad("توصيل 58 ولاية 2000 دج")
    first = AdRecord(ad_id="1", video_urls=["https://v.example/a/clip_n.mp4?x=1"])
    assert store.add(first, ok) and not store.add(first, ok)
    assert store.add(AdRecord(ad_id="2", video_urls=["https://v.example/b/clip_n.mp4?x=2"]), ok)
    assert store.add(AdRecord(ad_id="3", video_urls=["https://v.example/other_n.mp4"]), classify_ad("great product"))
    assert store.add(AdRecord(ad_id="4"), ok)
    assert [r["ad_id"] for r in store.pending()] == ["1"]
    assert [r["ad_id"] for r in store.pending(include_unknown=True)] == ["1", "3"]
    assert store.stats()["status"] == {"duplicate": 1, "new": 2, "no_video": 1}
    store.mark_done("1", original="a.m4a", wav="a.wav", duration=30.0, sample_rate=44100, sha256="abc")
    assert store.sha_exists("abc") and store.count_done() == 1
    assert store.export_csv(tmp_path / "ads.csv") == 1
    assert video_key("https://v.example/a/clip_n.mp4?x=1") == "clip_n.mp4"


# ------------------------------------------------------------------ audio


def _make_video(path: Path, *, with_audio: bool = True, seconds: float = 2.0) -> Path:
    command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=10:duration={seconds}"]
    if with_audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}", "-c:a", "aac"]
    subprocess.run([*command, "-c:v", "mpeg4", "-shortest", str(path)], check=True)
    return path


@needs_ffmpeg
def test_extract_keeps_original_stream_and_full_length(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "ad.mp4")
    result = audio.extract_audio(video, tmp_path / "out", "ad", wav_rate=24_000)
    assert result.original.suffix == ".m4a" and result.info.codec == "aac" and result.info.sample_rate == 44100
    wav = audio.probe(result.wav)
    assert wav is not None and (wav.sample_rate, wav.channels) == (24_000, 1)
    assert abs(wav.duration - 2.0) < 0.15
    # The working copy is never upsampled above the source.
    assert audio.extract_audio(video, tmp_path / "hi", "ad", wav_rate=48_000).wav_sample_rate == 44100


@needs_ffmpeg
def test_extract_folder_reports_silent_videos(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    videos = tmp_path / "videos"
    (videos / "shop").mkdir(parents=True)
    _make_video(videos / "shop" / "one.mp4")
    _make_video(videos / "mute.mp4", with_audio=False)
    (videos / "notes.txt").write_text("x")
    assert main(["extract", str(videos), "--out", str(tmp_path / "audio")]) == 0
    assert (tmp_path / "audio" / "wav" / "shop__one.wav").exists()
    assert not list((tmp_path / "audio").rglob("*.mp4"))
    assert "mute.mp4" in capsys.readouterr().out


@needs_ffmpeg
def test_videos_are_downloaded_several_at_once(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    for index in range(4):
        _make_video(site / f"v{index}_n.mp4", seconds=1.0 + index * 0.2)
    shutil.copy(site / "v0_n.mp4", site / "copy_n.mp4")
    active, peak, lock = [0], [0], threading.Lock()

    class SlowHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, directory=str(site), **kwargs)  # type: ignore[arg-type]

        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.5)
            try:
                super().do_GET()
            finally:
                with lock:
                    active[0] -= 1

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    out = tmp_path / "ads"
    store = AdStore(out / "ads.sqlite")
    ok = classify_ad("توصيل 58 ولاية 2000 دج")
    names = ["v0_n.mp4", "v1_n.mp4", "v2_n.mp4", "v3_n.mp4", "copy_n.mp4", "missing_n.mp4"]
    for index, name in enumerate(names):
        store.add(AdRecord(ad_id=str(index), video_urls=[f"{base}/{name}"]), ok)
    try:
        saved = _save_audio(store, out, include_unknown=False, wav_rate=24_000, workers=4)
    finally:
        server.shutdown()
    assert saved == 4 and peak[0] >= 3
    statuses = sorted(r["status"] for r in store.all_rows())
    assert statuses == ["done", "done", "done", "done", "duplicate", "failed"]
    assert len(list((out / "audio" / "wav").iterdir())) == 4 == len(list((out / "audio" / "original").iterdir()))


# ------------------------------------------------------------------ browser run against a local page

_BROWSER = os.environ.get("ADS_TEST_BROWSER")


@needs_ffmpeg
@pytest.mark.skipif(not _BROWSER, reason="set ADS_TEST_BROWSER to a Chromium executable to run")
def test_collect_end_to_end_against_local_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Same code path as a real run, with a local page standing in for the Ad Library."""
    pytest.importorskip("playwright")
    site = tmp_path / "site"
    site.mkdir()
    _make_video(site / "alg_n.mp4")
    _make_video(site / "card_n.mp4", seconds=1.0)
    _make_video(site / "foreign_n.mp4")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, directory=str(site), **kwargs)  # type: ignore[arg-type]

        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            foreign = {
                "ad_archive_id": "900900900",
                "page_name": "Temu",
                "snapshot": {"body": {"text": "Free shipping"}, "videos": [{"video_sd_url": f"{base}/foreign_n.mp4"}]},
            }
            body = json.dumps({"data": {"results": [foreign]}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    ad = json.loads(json.dumps(_AD))
    ad["snapshot"]["videos"] = [{"video_hd_url": f"{base}/alg_n.mp4"}]
    (site / "index.html").write_text(
        f"""<html><head><meta charset="utf-8"></head><body><script type="application/json">{json.dumps({"data": [ad]})}</script>
        <div><span>Library ID: 555666777</span><p>حذاء رياضي 4500 دج التوصيل 58 ولاية</p>
        <video src="{base}/card_n.mp4" muted></video></div>
        <script>fetch('/api/graphql/', {{method: 'POST'}});</script></body></html>""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "data_collection.cli.CollectorConfig",
        lambda **kw: CollectorConfig(**{**kw, "base_url": f"{base}/index.html", "idle_scrolls": 1, "scroll_pause": (0.2, 0.3)}),
    )
    out = tmp_path / "ads"
    try:
        code = main(["collect", "--out", str(out), "--headless", "--browser-path", str(_BROWSER),
                     "--keywords-file", str(_one_keyword(tmp_path))])  # fmt: skip
    finally:
        server.shutdown()
    assert code == 0
    store = AdStore(out / "ads.sqlite")
    rows = {r["ad_id"]: r for r in store.all_rows()}
    assert rows["111222333444"]["status"] == "done" and rows["555666777"]["status"] == "done"
    assert rows["900900900"]["origin"] == "foreign" and rows["900900900"]["status"] == "new"
    assert sorted(p.name for p in (out / "audio" / "wav").iterdir()) == ["111222333444.wav", "555666777.wav"]
    assert rows["555666777"]["category"] == "fashion" and rows["111222333444"]["category"] == "home"


def _one_keyword(tmp_path: Path) -> Path:
    path = tmp_path / "keywords.txt"
    path.write_text("توصيل\n", encoding="utf-8")
    return path


def test_collector_is_importable_without_a_browser() -> None:
    assert MetaAdLibraryCollector().config.country == "DZ"
