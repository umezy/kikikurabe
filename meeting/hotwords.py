"""文字起こしのモデルに渡す「ホットワード」（聞き取ってほしい人名・用語）を集める。

Qwen3-ASR（sherpa-onnx）と Whisper 系は、渡した語を聞き取りやすくなる。Parakeet には仕組みが無い。
Qwen3-ASR では音声・出力と同じ枠（512 トークン）を分け合うので、短く絞って渡す。
会議ごとの名前（Gemini メモで話していた人の表示名）を先に、辞書の語をその後に並べる。
"""

from __future__ import annotations

import re

from meeting import dictionary, gemini

# 渡す語の文字数の合計の上限。Qwen3-ASR は 48 トークンを超えると警告を出す
MAX_CHARS = 60
# 表示名を語に分ける区切り（かっこ・スラッシュ・空白など）
_SPLIT = re.compile(r"[()（）［］\[\]/／|｜,，、・\s“”\"'’]+")
_JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")


def name_parts(display: str) -> list[str]:
    """表示名を、呼ばれそうな語に分ける。例: 山田太郎（やまピー / Yamapy） → 山田太郎、やまピー、Yamapy"""
    parts = [p.strip("-_.") for p in _SPLIT.split(display)]
    return [p for p in parts if len(p) >= 2 and not p.isdigit()]


def collect(gemini_text: str | None, entries: list[dictionary.Entry]) -> list[str]:
    """渡す語。日本語の名前 → 辞書の語 → ローマ字の名前 の順に、MAX_CHARS まで。"""
    lines = gemini.parse(gemini_text) if gemini_text else []
    if not gemini.looks_like_transcript(lines):
        lines = []
    speakers = gemini.speakers(lines)
    parts = [p for s in speakers for p in name_parts(s)]
    japanese = [p for p in parts if _JAPANESE.search(p)]
    latin = [p for p in parts if not _JAPANESE.search(p)]
    words = [e.word for e in entries]
    result: list[str] = []
    total = 0
    for word in dict.fromkeys([*japanese, *words, *latin]):
        word = word.replace(",", " ").strip()
        if not word or total + len(word) > MAX_CHARS:
            continue
        result.append(word)
        total += len(word)
    return result
