"""Collect video ads shown in Algeria from the public Meta Ad Library.

The Ad Library is a public page (no login). This collector opens it in a real browser on
the user's computer, searches one keyword at a time with country = Algeria and
media type = video, scrolls, and reads the ads the page loads.

It deliberately does nothing to get around Meta's limits: one browser, human-speed
scrolling, and it stops as soon as the site answers "rate limit". Automated reading of
the Ad Library is still against Meta's terms; that decision belongs to whoever runs it.

Ads are read in two independent ways so that a change on Meta's side breaks only one:

* the JSON the page receives (``ad_archive_id`` objects, in GraphQL answers and in the
  first HTML);
* the visible cards themselves (every ``<video>`` and the text of the card around it).
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from .store import AdRecord

AD_LIBRARY_URL = "https://www.facebook.com/ads/library/"

# Words Algerian sellers put in their ads. Each one is a separate search.
DEFAULT_KEYWORDS = [
    "توصيل 58 ولاية", "توصيل 69 ولاية", "التوصيل لكل الولايات", "الدفع عند الاستلام", "التوصيل متوفر",
    "توصيل مجاني", "دج", "السعر دج", "اطلب الآن", "اطلبي الآن", "للطلب", "تخفيض", "عرض خاص", "برومو", "صولد",
    "الكمية محدودة", "ضمان", "جودة عالية", "متوفر الآن", "الجزائر", "ولاية", "واش", "بزاف", "خاوتي",
    "livraison 58 wilayas", "livraison 69 wilayas", "livraison disponible", "paiement à la livraison",
    "prix DA", "promo", "commandez", "Alger", "Oran", "Sétif", "Constantine",
    "وهران", "قسنطينة", "سطيف", "عنابة", "البليدة", "تلمسان", "بجاية", "باتنة", "تيزي وزو",
    "كريم", "عطر", "فستان", "حذاء", "ساعة", "هاتف", "سماعات", "مطبخ", "أطفال", "سيارة", "تكوين", "عسل",
]  # fmt: skip

_SCRIPT_JSON = re.compile(r'<script type="application/json"[^>]*>(.*?)</script>', re.DOTALL)
_LIBRARY_ID = re.compile(r"(?:Library ID|معرف المكتبة|معرّف المكتبة|ID dans la bibliothèque)\s*:?\s*(\d{6,})", re.IGNORECASE)
_VIDEO_KEYS = ("video_hd_url", "video_sd_url")

# Runs in the page: every <video> with the text of the smallest card that names its ID.
_DOM_SCRIPT = """
() => [...document.querySelectorAll('video')].map(v => {
  let n = v, text = '';
  for (let i = 0; i < 30 && n; i++) {
    n = n.parentElement;
    if (!n) break;
    const t = n.innerText || '';
    if (/(Library ID|معرف المكتبة|معرّف المكتبة|ID dans la bibliothèque)/i.test(t)) { text = t; break; }
  }
  return {src: v.currentSrc || v.src || '', text};
}).filter(x => x.src.startsWith('http') && x.text)
"""


def build_search_url(query: str, *, country: str = "DZ", active_only: bool = True, base_url: str = AD_LIBRARY_URL) -> str:
    params = {
        "active_status": "active" if active_only else "all",
        "ad_type": "all",
        "country": country,
        "media_type": "video",
        "search_type": "keyword_unordered",
        "q": query,
    }
    return f"{base_url}?{urlencode(params)}"


def is_rate_limited(payload: str) -> bool:
    return "Rate limit exceeded" in payload or '"code":1675004' in payload


def _json_documents(payload: str) -> Iterator[Any]:
    payload = payload.removeprefix("for (;;);").strip()
    try:
        yield json.loads(payload)
        return
    except ValueError:
        pass
    # Streamed GraphQL answers are several JSON documents, one per line.
    for line in payload.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                yield json.loads(line)
            except ValueError:
                continue


def _ad_objects(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if node.get("ad_archive_id"):
            yield node
            return
        for value in node.values():
            yield from _ad_objects(value)
    elif isinstance(node, list):
        for value in node:
            yield from _ad_objects(value)


def _values(node: Any, keys: tuple[str, ...]) -> Iterator[str]:
    if isinstance(node, dict):
        for key in keys:
            value = node.get(key)
            if isinstance(value, str) and value.startswith("http"):
                yield value
        for value in node.values():
            yield from _values(value, keys)
    elif isinstance(node, list):
        for value in node:
            yield from _values(value, keys)


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        inner = value.get("text")
        return inner if isinstance(inner, str) else ""
    return ""


def _record(ad: dict[str, Any], query: str) -> AdRecord:
    raw_snapshot = ad.get("snapshot")
    snapshot: dict[str, Any] = raw_snapshot if isinstance(raw_snapshot, dict) else {}
    cards = [c for c in (snapshot.get("cards") or []) if isinstance(c, dict)]
    bodies = [_text(snapshot.get("body")), _text(snapshot.get("link_description")), _text(snapshot.get("caption"))]
    for card in cards:
        bodies += [_text(card.get("body")), _text(card.get("title")), _text(card.get("link_description"))]
    text = "\n".join(dict.fromkeys(b for b in bodies if b))
    start = ad.get("start_date")
    # HD first: the audio track of the HD file is at least as good as the SD one.
    hd = list(_values(ad, ("video_hd_url",)))
    sd = list(_values(ad, ("video_sd_url",)))
    return AdRecord(
        ad_id=str(ad["ad_archive_id"]),
        page_id=str(ad.get("page_id") or snapshot.get("page_id") or ""),
        page_name=_text(ad.get("page_name")) or _text(snapshot.get("page_name")),
        title=_text(snapshot.get("title")),
        text=text,
        link_url=_text(snapshot.get("link_url")),
        cta=_text(snapshot.get("cta_text")),
        video_urls=list(dict.fromkeys(hd + sd)),
        start_date=int(start) if isinstance(start, int | float) else None,
        query=query,
    )


def parse_payload(payload: str, query: str = "") -> list[AdRecord]:
    """Read ads out of one JSON answer of the Ad Library."""
    records: dict[str, AdRecord] = {}
    for document in _json_documents(payload):
        for ad in _ad_objects(document):
            record = _record(ad, query)
            records.setdefault(record.ad_id, record)
    return list(records.values())


def parse_html(html: str, query: str = "") -> list[AdRecord]:
    """Read the ads embedded in the first HTML of a results page."""
    records: dict[str, AdRecord] = {}
    for block in _SCRIPT_JSON.findall(html):
        if "ad_archive_id" in block:
            for record in parse_payload(block, query):
                records.setdefault(record.ad_id, record)
    return list(records.values())


def parse_cards(cards: list[dict[str, str]], query: str = "") -> list[AdRecord]:
    """Build ads from what is visible on the page (fallback that needs no JSON)."""
    records: dict[str, AdRecord] = {}
    for card in cards:
        match = _LIBRARY_ID.search(card.get("text", ""))
        if match and card.get("src"):
            records.setdefault(
                match.group(1), AdRecord(ad_id=match.group(1), text=card["text"], video_urls=[card["src"]], query=query)
            )
    return list(records.values())


def merge(primary: list[AdRecord], fallback: list[AdRecord]) -> list[AdRecord]:
    """Prefer the structured record; use the visible card for missing ads or missing videos."""
    merged = {r.ad_id: r for r in primary}
    for record in fallback:
        known = merged.get(record.ad_id)
        if known is None:
            merged[record.ad_id] = record
        elif not known.video_urls:
            known.video_urls = record.video_urls
    return list(merged.values())


@dataclass
class CollectorConfig:
    country: str = "DZ"
    active_only: bool = True
    headless: bool = False
    max_ads_per_query: int = 400
    idle_scrolls: int = 6
    scroll_pause: tuple[float, float] = (2.0, 4.0)
    base_url: str = AD_LIBRARY_URL
    # Use the Chrome installed on the computer ("chrome") or Playwright's own browser (None).
    channel: str | None = None
    executable_path: str | None = None
    dump_dir: Path | None = None


class RateLimitedError(RuntimeError):
    pass


class MetaAdLibraryCollector:
    def __init__(self, config: CollectorConfig | None = None) -> None:
        self.config = config or CollectorConfig()

    def run(self, queries: list[str], on_ads: Callable[[str, list[AdRecord]], bool]) -> None:
        """Search each query and hand new ads to ``on_ads`` after every scroll.

        ``on_ads`` returns False to stop the whole run (for example when the target
        number of clips is reached).
        """
        from playwright.sync_api import sync_playwright

        cfg = self.config
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=cfg.headless, channel=cfg.channel, executable_path=cfg.executable_path
            )
            try:
                page = browser.new_context(locale="en-US", viewport={"width": 1366, "height": 900}).new_page()
                responses: list[Any] = []
                page.on("response", lambda r: responses.append(r) if "/api/graphql" in r.url else None)
                for query in queries:
                    if not self._search(page, responses, query, on_ads):
                        return
            finally:
                browser.close()

    def _drain(self, responses: list[Any], query: str) -> list[AdRecord]:
        records: list[AdRecord] = []
        while responses:
            response = responses.pop(0)
            try:
                payload = response.text()
            except Exception:  # noqa: BLE001, S112 - body gone after navigation; the DOM pass still sees the ad
                continue
            if is_rate_limited(payload):
                raise RateLimitedError(query)
            if self.config.dump_dir is not None and "ad_archive_id" in payload:
                self.config.dump_dir.mkdir(parents=True, exist_ok=True)
                (self.config.dump_dir / f"{int(time.time() * 1000)}.json").write_text(payload, encoding="utf-8")
            records += parse_payload(payload, query)
        return records

    def _search(
        self, page: Any, responses: list[Any], query: str, on_ads: Callable[[str, list[AdRecord]], bool]
    ) -> bool:
        cfg = self.config
        responses.clear()
        page.goto(
            build_search_url(query, country=cfg.country, active_only=cfg.active_only, base_url=cfg.base_url),
            wait_until="domcontentloaded",
            timeout=90_000,
        )
        page.wait_for_timeout(6000)
        seen: set[str] = set()
        idle = 0
        structured = parse_html(page.content(), query)
        while True:
            structured += self._drain(responses, query)
            cards = parse_cards(page.evaluate(_DOM_SCRIPT), query)
            fresh = [r for r in merge(structured, cards) if r.ad_id not in seen and r.video_urls]
            structured = []
            seen.update(r.ad_id for r in fresh)
            if fresh:
                idle = 0
                if not on_ads(query, fresh):
                    return False
            else:
                idle += 1
            if idle >= cfg.idle_scrolls or len(seen) >= cfg.max_ads_per_query:
                return True
            page.mouse.wheel(0, 5000)
            page.wait_for_timeout(int(random.uniform(*cfg.scroll_pause) * 1000))
