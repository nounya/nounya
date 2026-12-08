"""Take a video (local file or direct URL) and keep only its audio.

Two files are written per video:

* the original audio stream, copied bit for bit (no re-encoding, nothing lost);
* a working copy as mono WAV for the dataset pipeline. Its sample rate is never raised
  above the source rate, and the audio is never trimmed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".3gp", ".ts", ".wmv"}
_CONTAINER = {"aac": ".m4a", "mp3": ".mp3", "opus": ".opus", "vorbis": ".ogg", "flac": ".flac"}
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
MAX_DOWNLOAD_BYTES = 400 * 2**20


class AudioError(RuntimeError):
    pass


class NoAudioError(AudioError):
    """The video has no audio stream at all."""


@dataclass(frozen=True)
class AudioInfo:
    codec: str
    sample_rate: int
    channels: int
    duration: float


@dataclass(frozen=True)
class ExtractResult:
    original: Path
    wav: Path
    info: AudioInfo
    wav_sample_rate: int
    sha256: str


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise AudioError(f"{tool} was not found. Install FFmpeg and make sure it is on the PATH.")


def probe(path: Path) -> AudioInfo | None:
    """Describe the first audio stream of a media file, or return None when there is none."""
    run = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,sample_rate,channels:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if run.returncode != 0:
        raise AudioError(f"cannot read {path.name}: {run.stderr.strip()[:200]}")
    data = json.loads(run.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        return None
    stream = streams[0]
    return AudioInfo(
        codec=str(stream.get("codec_name", "")),
        sample_rate=int(stream.get("sample_rate") or 0),
        channels=int(stream.get("channels") or 0),
        duration=float((data.get("format") or {}).get("duration") or 0.0),
    )


def _ffmpeg(args: list[str]) -> None:
    run = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise AudioError(run.stderr.strip()[-300:] or "ffmpeg failed")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_audio(video: Path, out_dir: Path, stem: str, *, wav_rate: int = 24_000) -> ExtractResult:
    """Write ``original/<stem>.<ext>`` and ``wav/<stem>.wav`` from one video file."""
    info = probe(video)
    if info is None:
        raise NoAudioError(f"{video.name} has no audio stream")
    original_dir, wav_dir = out_dir / "original", out_dir / "wav"
    original_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    original = original_dir / f"{stem}{_CONTAINER.get(info.codec, '.mka')}"
    _ffmpeg(["-i", str(video), "-vn", "-map", "0:a:0", "-c:a", "copy", str(original)])
    # Downsampling is fine; raising the rate would only fake quality.
    rate = min(wav_rate, info.sample_rate) if info.sample_rate else wav_rate
    wav = wav_dir / f"{stem}.wav"
    _ffmpeg(["-i", str(original), "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(wav)])
    return ExtractResult(original=original, wav=wav, info=info, wav_sample_rate=rate, sha256=file_sha256(original))


def download(url: str, dest: Path, *, timeout: float = 60.0) -> Path:
    """Download a direct media URL to ``dest``."""
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response, dest.open("wb") as out:
        total = 0
        while block := response.read(1 << 18):
            total += len(block)
            if total > MAX_DOWNLOAD_BYTES:
                raise AudioError("file is larger than the download limit")
            out.write(block)
    if dest.stat().st_size == 0:
        raise AudioError("empty download")
    return dest


def audio_from_url(url: str, out_dir: Path, stem: str, *, wav_rate: int = 24_000) -> ExtractResult:
    """Download a video, keep its audio, and delete the video."""
    with tempfile.TemporaryDirectory(prefix="ad_video_") as tmp:
        video = download(url, Path(tmp) / "video.bin")
        return extract_audio(video, out_dir, stem, wav_rate=wav_rate)


def extract_folder(videos_dir: Path, out_dir: Path, *, wav_rate: int = 24_000) -> list[tuple[Path, ExtractResult | str]]:
    """Extract the audio of every video in a folder (sub-folders included).

    Returns one entry per video: the result, or the reason it was skipped.
    """
    require_ffmpeg()
    results: list[tuple[Path, ExtractResult | str]] = []
    videos = sorted(p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    for video in videos:
        relative = video.relative_to(videos_dir).with_suffix("")
        stem = "__".join(relative.parts)
        if (out_dir / "wav" / f"{stem}.wav").exists():
            results.append((video, "already extracted"))
            continue
        try:
            results.append((video, extract_audio(video, out_dir, stem, wav_rate=wav_rate)))
        except AudioError as error:
            results.append((video, str(error)))
    return results
