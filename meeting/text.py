"""文字の比較に使う、表記をそろえる処理。"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_PUNCT = re.compile(r"[\s、。，．,.!?！？「」『』（）()…・〜~\-―\"'“”]")

_KANJI_DIGITS = {c: i for i, c in enumerate("〇一二三四五六七八九")}
_KANJI_UNITS = {"十": 10, "百": 100, "千": 1000}
# 万・億・兆は算用数字でも「100億」のように書くので、そのまま残す
_KANJI_NUMBER = re.compile(f"[{''.join(_KANJI_DIGITS)}{''.join(_KANJI_UNITS)}]+")


def _kanji_to_digits(match: re.Match) -> str:
    text = match.group()
    if not any(c in _KANJI_UNITS for c in text):
        # 「二〇二六」のように、1 文字ずつ数字を並べた書き方
        return "".join(str(_KANJI_DIGITS[c]) for c in text)
    total, current = 0, None
    for c in text:
        if c in _KANJI_UNITS:
            total += (1 if current is None else current) * _KANJI_UNITS[c]
            current = None
        else:
            current = _KANJI_DIGITS[c] if current is None else current * 10 + _KANJI_DIGITS[c]
    return str(total + (current or 0))


def normalize(text: str) -> str:
    """全角半角・空白・句読点の違いを無くし、漢数字を算用数字にする。"""
    text = _PUNCT.sub("", unicodedata.normalize("NFKC", text))
    return _KANJI_NUMBER.sub(_kanji_to_digits, text)


_SMALL_KANA = str.maketrans("ぁぃぅぇぉっゃゅょゎゕゖ", "あいうえおつやゆよわかけ")


def fold_kana(text: str) -> str:
    """normalize に加えて、カタカナをひらがなに、濁点・半濁点と小書きの違いを無くす。

    OCR は「ぶ」と「ぷ」、「シ」と「ジ」のような点の有無を読み違えやすいので、名前を寄せるときに使う。
    """
    t = normalize(text).lower()
    t = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in t)
    t = unicodedata.normalize("NFD", t).replace("゙", "").replace("゚", "")
    return unicodedata.normalize("NFC", t).translate(_SMALL_KANA)


def name_similarity(a: str, b: str) -> float:
    """名前の似ている度合い（0〜1）。濁点・半濁点やカタカナとひらがなの違いだけなら 0.99。"""
    raw = SequenceMatcher(None, normalize(a).lower(), normalize(b).lower(), autojunk=False).ratio()
    folded = SequenceMatcher(None, fold_kana(a), fold_kana(b), autojunk=False).ratio()
    return max(raw, folded * 0.99)
