"""入力ファイルの種類の判定と、ffprobe での長さ・録音開始時刻の読み取り。"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
# .webm は音声だけのこともある。画面の読み取りでは映像があるかを確かめてから使う
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
# Gemini メモの文字起こしやチャットの書き出しなど、文字の資料
TEXT_EXTS = {".txt", ".md", ".vtt", ".srt", ".sbv", ".json", ".csv"}


def kind_of(path: Path) -> str | None:
    """'audio' / 'video' / 'text' のどれか。扱えない拡張子なら None。"""
    ext = path.suffix.lower()
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in TEXT_EXTS:
        return "text"
    return None


@dataclass(frozen=True)
class MediaInfo:
    duration_sec: float | None = None
    # ファイルに記録された録音・録画の開始時刻（PC のタイムゾーンに直したもの）
    created_at: datetime | None = None


def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


def probe(path: Path) -> MediaInfo:
    """ffprobe で長さと開始時刻を読む。ffprobe が無い、または読めないときは空の情報を返す。"""
    exe = shutil.which("ffprobe")
    if exe is None:
        return MediaInfo()
    try:
        result = subprocess.run(
            [exe, "-v", "error", "-print_format", "json", "-show_format", str(path)],
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return MediaInfo()
    return parse_probe(result.stdout.decode("utf-8", errors="replace"))


def parse_probe(text: str) -> MediaInfo:
    try:
        fmt = json.loads(text).get("format", {})
    except (json.JSONDecodeError, AttributeError):
        return MediaInfo()

    duration = None
    try:
        duration = float(fmt["duration"])
    except (KeyError, TypeError, ValueError):
        pass

    created_at = None
    raw = (fmt.get("tags") or {}).get("creation_time")
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            parsed = None
        # タイムゾーンの無い値は、どの時刻か分からないので使わない
        if parsed is not None and parsed.tzinfo is not None:
            created_at = parsed.astimezone()

    return MediaInfo(duration_sec=duration, created_at=created_at)
