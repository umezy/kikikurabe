"""録画から資料の画面を取り出して文字を読み取り、チャットの書き出しも読み込む（materials.md と materials.json）。

画像はファイルに書かず、ffmpeg から受け取ってそのまま Windows 標準の OCR に渡す。PC の外には出さない。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from meeting.meeting import InputFile
from meeting.text import name_similarity, normalize
from meeting.transcript import clock

MATERIALS_MD = "materials.md"
MATERIALS_JSON = "materials.json"

# 画面の変化を調べるときの、1 秒ごとの縮小画像の大きさ
THUMB_W, THUMB_H = 160, 90
# 明るさ（0〜1）がこれ以上変わった画素を「変わった画素」と数える。動画の圧縮の揺らぎは数えない
PIXEL_DIFF = 0.1
# 直前に残した画面と比べて、変わった画素がこの割合以上なら切り替わりとみなす。
# 白地に文字だけの資料は、変わる画素が少ない（見出しと 1 行が変わって 5% ほど）
CHANGE = 0.005
# 切り替わりの途中（アニメーションやスクロール）や、動いているカメラの映像を避けるため、
# 次の 1 秒と比べて変わった画素がこの割合以上なら、落ち着くまで待つ
SETTLED = 0.01
# 読み取った文字がこれより少ない画面は資料として残さない（「質疑応答」は 4 文字）
MIN_CHARS = 3
# 直前の資料とこれ以上同じ文字なら、同じ資料とみなす
SAME_TEXT = 0.85
# 参加者の名前の札（Meet の録画で話している人の枠の左下など）とみなす、名前との似ている度合いと、
# 名前と「あなた」のほかに付いていてよい文字数（マイクの印の読み違いなど）
NAME_LINE = 0.6
NAME_EXTRA = 2
_SELF_WORDS = ("あなた", "you", "自分")


class MaterialsError(Exception):
    """録画を読めないときのエラー。"""


@dataclass(frozen=True)
class Slide:
    time: float
    text: str


@dataclass(frozen=True)
class ChatMessage:
    time: float
    name: str
    text: str


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise MaterialsError("ffmpeg が見つかりません。")
    return exe


def video_size(path: Path) -> tuple[int, int] | None:
    """映像の幅と高さ。映像が無ければ None。"""
    exe = shutil.which("ffprobe")
    if exe is None:
        raise MaterialsError("ffprobe が見つかりません。")
    result = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "json", str(path)],
        capture_output=True,
    )  # fmt: skip
    try:
        streams = json.loads(result.stdout.decode("utf-8", errors="replace")).get("streams", [])
    except json.JSONDecodeError:
        return None
    if not streams:
        return None
    return int(streams[0]["width"]), int(streams[0]["height"])


def thumbnails(path: Path) -> np.ndarray:
    """1 秒ごとの白黒の縮小画像。形は (秒数, 高さ, 幅)、値は 0〜1。"""
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-an",
           "-vf", f"fps=1,scale={THUMB_W}:{THUMB_H},format=gray", "-f", "rawvideo", "-"]  # fmt: skip
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise MaterialsError(result.stderr.decode("utf-8", errors="replace").strip())
    frames = np.frombuffer(result.stdout, dtype=np.uint8)
    n = frames.size // (THUMB_W * THUMB_H)
    return frames[: n * THUMB_W * THUMB_H].reshape(n, THUMB_H, THUMB_W).astype(np.float32) / 255


def change_points(thumbs: np.ndarray) -> list[int]:
    """画面が切り替わって落ち着いた秒の一覧。最初の画面も含める。"""
    if len(thumbs) == 0:
        return []
    points = [0]
    kept = thumbs[0]
    for i in range(1, len(thumbs)):
        if changed(thumbs[i], kept) < CHANGE:
            continue
        if i + 1 < len(thumbs) and changed(thumbs[i + 1], thumbs[i]) >= SETTLED:
            continue  # まだ動いている
        points.append(i)
        kept = thumbs[i]
    return points


def changed(a: np.ndarray, b: np.ndarray) -> float:
    """2 つの縮小画像で、明るさが PIXEL_DIFF 以上変わった画素の割合。"""
    return float(np.mean(np.abs(a - b) >= PIXEL_DIFF))


def frame_rgba(path: Path, sec: float, size: tuple[int, int]) -> bytes:
    """その秒の画面を、元の大きさの RGBA で取り出す。"""
    w, h = size
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{sec:.3f}", "-i", str(path),
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-"]  # fmt: skip
    result = subprocess.run(cmd, capture_output=True)
    data = result.stdout
    if result.returncode != 0 or len(data) < w * h * 4:
        raise MaterialsError(f"{clock(sec)} の画面を取り出せません: {path}")
    return data[: w * h * 4]


# 日本語の OCR は文字の間に空白が入るので、日本語どうしと、日本語と数字の間の空白は消す。
# ただし「Q3 前年比」のように英字の付いた数字の後ろは残す
_CJK = "[　-ヿ㐀-鿿＀-￯]"
_CJK_SPACE = re.compile(rf"(?<={_CJK}) (?={_CJK}|\d)|(?<![A-Za-z\d])(\d+) (?={_CJK})")


def tidy(text: str) -> str:
    lines = [_CJK_SPACE.sub(lambda m: m.group(1) or "", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def windows_ocr():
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

    def recognize(rgba: bytes, width: int, height: int) -> str:
        writer = DataWriter()
        writer.write_bytes(rgba)
        bitmap = SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(), BitmapPixelFormat.RGBA8, width, height
        )

        async def run():
            return await engine.recognize_async(bitmap)

        result = asyncio.run(run())
        return "\n".join(line.text for line in result.lines)

    return recognize


def is_name_line(line: str, names: list[str]) -> bool:
    """参加者の名前の札の行か。名前そのもの、名前に数文字付いたもの、名前の読み違いを含む。"""
    n = normalize(line).lower()
    for word in _SELF_WORDS:
        n = n.replace(word, "")
    if not n:
        return False
    for name in names:
        k = normalize(name).lower()
        if len(k) < 2:
            continue
        if k in n and len(n) - len(k) <= NAME_EXTRA:
            return True
        if abs(len(n) - len(k)) <= NAME_EXTRA and name_similarity(n, k) >= NAME_LINE:
            return True
    return False


def strip_names(text: str, names: list[str]) -> str:
    """画面の文字から、参加者の名前の札の行を除く。"""
    if not names:
        return text
    return "\n".join(line for line in text.splitlines() if not is_name_line(line, names))


def read_slides(path: Path, offset: float, ocr, log, names: list[str] = ()) -> list[Slide]:
    """録画から資料の画面を取り出し、文字を読み取る。時刻は会議の時刻（録画の時刻 + offset）。

    names は参加者の名前。話している人の枠に出る名前の札は資料ではないので除く。
    """
    size = video_size(path)
    if size is None:
        return []
    log(f"録画の画面の切り替わりを調べています: {path.name}")
    points = change_points(thumbnails(path))
    log(f"  {len(points)} か所で文字を読み取ります")
    slides: list[Slide] = []
    names = list(names)
    for sec in points:
        text = strip_names(tidy(ocr(frame_rgba(path, sec, size), *size)), names).strip()
        if len(normalize(text)) < MIN_CHARS:
            continue
        if slides and _similar(slides[-1].text, text) >= SAME_TEXT:
            continue
        slides.append(Slide(sec + offset, text))
    return slides


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b), autojunk=False).ratio()


_SBV_TIME = re.compile(r"^(\d+):(\d{2}):(\d{2})(?:\.\d+)?,")


def read_chat(text: str, offset: float) -> list[ChatMessage]:
    """Meet の録画と一緒に保存されるチャット（.sbv）を読む。"""
    messages = []
    current = None
    for line in text.lstrip("﻿").splitlines():
        if m := _SBV_TIME.match(line):
            h, mnt, s = (int(x) for x in m.groups())
            current = h * 3600 + mnt * 60 + s
            continue
        if current is None or not line.strip():
            continue
        name, sep, said = line.partition(":")
        if sep and said.strip():
            messages.append(ChatMessage(current + offset, name.strip(), said.strip()))
        else:
            messages.append(ChatMessage(current + offset, "", line.strip()))
    return messages


def render(title: str, slides: list[Slide], chat: list[ChatMessage]) -> str:
    lines = [f"# 資料とチャット: {title}", ""]
    if slides:
        lines += ["## 画面に出た資料", ""]
        for i, s in enumerate(slides, 1):
            lines += [f"### [{clock(s.time)}] {i} 枚目", "", "```text", s.text, "```", ""]
    if chat:
        lines += ["## チャット", ""]
        for m in chat:
            who = f"**{m.name}**: " if m.name else ""
            lines.append(f"- [{clock(m.time)}] {who}{m.text}")
        lines.append("")
    return "\n".join(lines)


def run(
    meeting_dir: Path,
    title: str,
    started_at: datetime,
    inputs: list[InputFile],
    log=lambda message: print(message, file=sys.stderr),
    ocr=None,
    names: list[str] = (),
) -> tuple[list[Slide], list[ChatMessage]]:
    """録画とチャットの書き出しを読み、materials.md と materials.json を書く。どちらも無ければ何もしない。

    names は参加者の名前（Gemini の表示名、画面で読んだ名前、保存済みの声の名前）。名前の札だけの画面は残さない。
    """
    videos = [i for i in inputs if i.kind == "video"]
    chats = [i for i in inputs if i.kind == "text" and i.path.suffix.lower() == ".sbv"]
    if not videos and not chats:
        return [], []

    slides: list[Slide] = []
    if videos:
        ocr = ocr or windows_ocr()
        if ocr is None:
            log(
                "Windows の日本語 OCR が使えないので、録画の資料は読み取りません（docs/setup.md の手順で入れられます）。"
            )
        else:
            for v in videos:
                offset = (v.estimated_start() - started_at).total_seconds()
                slides += read_slides(v.path, offset, ocr, log, names)

    # チャットの時刻は録画の始まりからの時間。録画が無ければ会議の始まりからとみなす
    chat_offset = (videos[0].estimated_start() - started_at).total_seconds() if videos else 0.0
    chat: list[ChatMessage] = []
    for c in chats:
        chat += read_chat(c.path.read_text(encoding="utf-8", errors="replace"), chat_offset)

    slides.sort(key=lambda s: s.time)
    chat.sort(key=lambda m: m.time)
    if not slides and not chat:
        return [], []
    (meeting_dir / MATERIALS_MD).write_text(render(title, slides, chat), encoding="utf-8")
    data = {
        "schema": 1,
        "slides": [asdict(s) for s in slides],
        "chat": [asdict(m) for m in chat],
    }
    (meeting_dir / MATERIALS_JSON).write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    log(f"資料 {len(slides)} 枚、チャット {len(chat)} 件を書きました: {meeting_dir / MATERIALS_MD}")
    return slides, chat
