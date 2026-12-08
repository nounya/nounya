"""SQLite record of every ad seen: what it is, why it was kept or dropped, where its audio is.

The database is what makes a long collection resumable: an ad seen twice is stored once,
and a creative reused by several ads is downloaded once.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .classify import AdClassification

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ads (
    ad_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    page_id TEXT, page_name TEXT, title TEXT, text TEXT, link_url TEXT, cta TEXT,
    video_url TEXT, video_key TEXT, start_date INTEGER, query TEXT, collected_at INTEGER,
    origin TEXT, alg_score INTEGER, foreign_score INTEGER, evidence TEXT,
    category TEXT, delivery INTEGER, wilayas_count INTEGER, delivery_nationwide INTEGER,
    has_price INTEGER, has_phone INTEGER,
    status TEXT NOT NULL DEFAULT 'new',
    audio_original TEXT, audio_wav TEXT, duration REAL, sample_rate INTEGER, audio_sha256 TEXT, error TEXT
);
CREATE INDEX IF NOT EXISTS ads_video_key ON ads(video_key);
CREATE INDEX IF NOT EXISTS ads_sha ON ads(audio_sha256);
"""

EXPORT_COLUMNS = [
    "ad_id", "page_name", "category", "origin", "delivery", "delivery_nationwide", "wilayas_count", "has_price",
    "has_phone", "duration", "sample_rate", "audio_wav", "audio_original", "title", "text", "link_url", "evidence",
    "start_date", "query", "status",
]  # fmt: skip


@dataclass
class AdRecord:
    ad_id: str
    source: str = "meta_ad_library"
    page_id: str = ""
    page_name: str = ""
    title: str = ""
    text: str = ""
    link_url: str = ""
    cta: str = ""
    video_urls: list[str] = field(default_factory=list)
    start_date: int | None = None
    query: str = ""

    @property
    def searchable_text(self) -> str:
        return "\n".join(part for part in (self.title, self.text, self.link_url) if part)


def video_key(url: str) -> str:
    """Stable identity of a video file: its file name, without the signed query string."""
    return urlsplit(url).path.rsplit("/", 1)[-1]


class AdStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def add(self, record: AdRecord, result: AdClassification) -> bool:
        """Store an ad. Returns False when it was already known.

        A known ad only gets its video URL refreshed (the links expire) while its audio
        has not been saved yet.
        """
        url = record.video_urls[0] if record.video_urls else ""
        key = video_key(url) if url else ""
        known = self._db.execute("SELECT status FROM ads WHERE ad_id = ?", (record.ad_id,)).fetchone()
        if known is not None:
            if url and known["status"] in ("new", "failed"):
                self._db.execute("UPDATE ads SET video_url = ?, status = 'new' WHERE ad_id = ?", (url, record.ad_id))
                self._db.commit()
            return False
        status = "new"
        if not url:
            status = "no_video"
        elif self._db.execute("SELECT 1 FROM ads WHERE video_key = ? LIMIT 1", (key,)).fetchone():
            status = "duplicate"
        self._db.execute(
            "INSERT INTO ads (ad_id, source, page_id, page_name, title, text, link_url, cta, video_url, video_key,"
            " start_date, query, collected_at, origin, alg_score, foreign_score, evidence, category, delivery,"
            " wilayas_count, delivery_nationwide, has_price, has_phone, status)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                record.ad_id, record.source, record.page_id, record.page_name, record.title, record.text,
                record.link_url, record.cta, url, key, record.start_date, record.query, int(time.time()),
                result.origin, result.alg_score, result.foreign_score, json.dumps(result.evidence, ensure_ascii=False),
                result.category, int(result.delivery), result.wilayas_count, int(result.delivery_nationwide),
                int(result.has_price), int(result.has_phone), status,
            ),
        )  # fmt: skip
        self._db.commit()
        return True

    def reclassify(self, ad_id: str, result: AdClassification) -> None:
        self._db.execute(
            "UPDATE ads SET origin=?, alg_score=?, foreign_score=?, evidence=?, category=?, delivery=?,"
            " wilayas_count=?, delivery_nationwide=?, has_price=?, has_phone=? WHERE ad_id=?",
            (
                result.origin, result.alg_score, result.foreign_score, json.dumps(result.evidence, ensure_ascii=False),
                result.category, int(result.delivery), result.wilayas_count, int(result.delivery_nationwide),
                int(result.has_price), int(result.has_phone), ad_id,
            ),
        )  # fmt: skip
        self._db.commit()

    def all_rows(self) -> list[sqlite3.Row]:
        return list(self._db.execute("SELECT * FROM ads"))

    def pending(self, *, include_unknown: bool = False) -> list[sqlite3.Row]:
        """Ads accepted by the text filter whose audio has not been saved yet."""
        origins = ("algerian", "unknown") if include_unknown else ("algerian",)
        marks = ",".join("?" * len(origins))
        return list(
            self._db.execute(f"SELECT * FROM ads WHERE status = 'new' AND origin IN ({marks})", origins)
        )

    def sha_exists(self, sha256: str) -> bool:
        return self._db.execute("SELECT 1 FROM ads WHERE audio_sha256 = ? LIMIT 1", (sha256,)).fetchone() is not None

    def mark_done(
        self, ad_id: str, *, original: str, wav: str, duration: float, sample_rate: int, sha256: str
    ) -> None:
        self._db.execute(
            "UPDATE ads SET status='done', audio_original=?, audio_wav=?, duration=?, sample_rate=?, audio_sha256=?,"
            " error=NULL WHERE ad_id=?",
            (original, wav, duration, sample_rate, sha256, ad_id),
        )
        self._db.commit()

    def mark(self, ad_id: str, status: str, error: str = "") -> None:
        self._db.execute("UPDATE ads SET status=?, error=? WHERE ad_id=?", (status, error[:300], ad_id))
        self._db.commit()

    def count_done(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM ads WHERE status='done'").fetchone()[0])

    def stats(self) -> dict[str, dict[str, int]]:
        def group(column: str, where: str = "") -> dict[str, int]:
            rows = self._db.execute(f"SELECT {column}, COUNT(*) FROM ads {where} GROUP BY {column}")
            return {str(key): int(count) for key, count in rows}

        done = "WHERE status='done'"
        hours = self._db.execute(f"SELECT COALESCE(SUM(duration), 0) FROM ads {done}").fetchone()[0] / 3600
        nationwide = self._db.execute(f"SELECT COUNT(*) FROM ads {done} AND delivery_nationwide=1").fetchone()[0]
        return {
            "origin": group("origin"),
            "status": group("status"),
            "audio_by_category": group("category", done),
            "audio": {"clips": self.count_done(), "minutes": int(hours * 60), "delivery_nationwide": int(nationwide)},
        }

    def export_csv(self, path: Path, *, only_done: bool = True) -> int:
        where = "WHERE status='done'" if only_done else ""
        rows = list(self._db.execute(f"SELECT * FROM ads {where} ORDER BY category, page_name"))
        # utf-8-sig so that Excel opens the Arabic text correctly.
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(EXPORT_COLUMNS)
            for row in rows:
                writer.writerow([row[column] for column in EXPORT_COLUMNS])
        return len(rows)
