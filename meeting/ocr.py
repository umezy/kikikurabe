"""画面の文字を読む OCR。行ごとの文字と位置を返す。

Windows では標準の日本語 OCR（Windows.Media.Ocr）を使い、無ければ Tesseract（jpn）を使う。
画像はファイルに書かず、メモリから直接渡す。PC の外には出さない。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Line:
    """読み取った 1 行。位置は渡した画像の左上からの画素。"""

    text: str
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


# 画像（高さ, 幅, 3 の RGB）→ 読み取った行
Engine = Callable[[np.ndarray], list[Line]]

# OCR が読みやすい画面の高さ。低い画面は、この高さに近くなるよう整数倍に広げてから渡す。
# Windows の OCR は、1080p の Meet の録画の名前（文字の高さ 24 画素ほど）のままだと短いひらがなの名前を
# 読めず、2 倍にすると読めた（3 倍ではまた読めなかった）。Tesseract は広げると読み違えが増えた
WINDOWS_HEIGHT = 2160
TESSERACT_HEIGHT = 1080


def preferred_height(engine: Engine) -> int:
    return getattr(engine, "preferred_height", TESSERACT_HEIGHT)


def find_engine() -> Engine | None:
    """使える OCR。どちらも無ければ None。"""
    return windows_engine() or tesseract_engine()


def windows_engine() -> Engine | None:
    """Windows 標準の日本語 OCR。使えなければ None。"""
    if sys.platform != "win32":
        return None
    try:
        import asyncio

        from winrt.windows.globalization import Language
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.storage.streams import DataWriter
    except ImportError:
        return None
    language = Language("ja")
    if not OcrEngine.is_language_supported(language):
        return None
    engine = OcrEngine.try_create_from_language(language)

    def recognize(rgb: np.ndarray) -> list[Line]:
        h, w = rgb.shape[:2]
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        writer = DataWriter()
        writer.write_bytes(rgba.tobytes())
        bitmap = SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(), BitmapPixelFormat.RGBA8, w, h
        )

        async def run():
            return await engine.recognize_async(bitmap)

        lines = []
        for line in asyncio.run(run()).lines:
            rects = [word.bounding_rect for word in line.words]
            if not rects:
                continue
            x0 = min(r.x for r in rects)
            y0 = min(r.y for r in rects)
            x1 = max(r.x + r.width for r in rects)
            y1 = max(r.y + r.height for r in rects)
            lines.append(Line(line.text, x0, y0, x1 - x0, y1 - y0))
        return lines

    recognize.preferred_height = WINDOWS_HEIGHT
    return recognize


def tesseract_engine() -> Engine | None:
    """Tesseract（日本語と英語）。入っていなければ None。"""
    exe = shutil.which("tesseract")
    if exe is None:
        return None
    try:
        langs = subprocess.run([exe, "--list-langs"], capture_output=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    if b"jpn" not in langs.split():
        return None

    def recognize(rgb: np.ndarray) -> list[Line]:
        h, w = rgb.shape[:2]
        # PPM ならライブラリなしで渡せる
        ppm = f"P6\n{w} {h}\n255\n".encode() + np.ascontiguousarray(rgb, np.uint8).tobytes()
        result = subprocess.run(
            [exe, "stdin", "stdout", "-l", "jpn+eng", "--psm", "11", "tsv"],
            input=ppm,
            capture_output=True,
            timeout=60,
        )
        return parse_tsv(result.stdout.decode("utf-8", errors="replace"))

    recognize.preferred_height = TESSERACT_HEIGHT
    return recognize


def parse_tsv(tsv: str) -> list[Line]:
    """Tesseract の TSV を行にまとめる。"""
    words: dict[tuple, list[tuple[str, int, int, int, int]]] = {}
    for row in tsv.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12 or cols[0] != "5" or not cols[11].strip():
            continue
        key = (cols[1], cols[2], cols[3], cols[4])
        x, y, w, h = (int(c) for c in cols[6:10])
        words.setdefault(key, []).append((cols[11].strip(), x, y, w, h))
    lines = []
    for ws in words.values():
        x0 = min(w[1] for w in ws)
        y0 = min(w[2] for w in ws)
        x1 = max(w[1] + w[3] for w in ws)
        y1 = max(w[2] + w[4] for w in ws)
        lines.append(Line(" ".join(w[0] for w in ws), x0, y0, x1 - x0, y1 - y0))
    return lines
