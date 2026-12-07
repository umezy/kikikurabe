"""辞書を読む。人名・社名・製品名・用語の正しい書き方と、よくある聞き間違いの表。

議事録づくりでは、文字起こしの誤りを直す手がかりとして Claude への依頼に添える。
会議に出た人の名前が入るので、Git には入れず、PC の中だけ（ホームの .kikikurabe\\words.md）に置く。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from meeting.config import data_dir

DICTIONARY_ENV = "KIKIKURABE_DICTIONARY"
DICTIONARY_FILE = "words.md"

TEMPLATE = """\
# 辞書

会議でよく出る人名・社名・製品名・用語の、正しい書き方とよくある聞き間違いの表です。
議事録を作るとき、文字起こしの誤りを直す手がかりとして、Claude への依頼に毎回添えます。

- 1 行に 1 語。空の行や、正しい書き方が空の行は読み飛ばします。
- よくある聞き間違い: 文字起こしで出た誤った書き方を「、」で区切って書きます（corrections.md の「修正前」が例になります）。
- 種類: 人名・社名・製品・用語 など。メモ: 部署や、どの会議で出るかなど。
- 議事録を作り終えたら、新しく分かった名前や用語を足す案を Claude が出します。
- 会議に出た人の名前が入るので、このファイルは PC の中だけに置き、Git には入れません。

| 正しい書き方 | 読み | よくある聞き間違い | 種類 | メモ |
|---|---|---|---|---|
"""


@dataclass(frozen=True)
class Entry:
    word: str
    reading: str = ""
    mistakes: tuple[str, ...] = ()
    kind: str = ""
    note: str = ""


def dictionary_path() -> Path:
    """辞書の場所。環境変数があればそちら、無ければホームの .kikikurabe\\words.md。"""
    override = os.environ.get(DICTIONARY_ENV)
    if override:
        return Path(override)
    return data_dir() / DICTIONARY_FILE


def write_template(path: Path | None = None) -> tuple[Path, bool]:
    """辞書のファイルが無ければ、説明と表の見出しだけのものを作る。(場所, 作ったか)。"""
    path = path or dictionary_path()
    if path.exists():
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE, encoding="utf-8")
    return path, True


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse(text: str) -> list[Entry]:
    """Markdown の表の行を読む。見出しの行と区切りの行、正しい書き方が空の行は飛ばす。"""
    entries = []
    for line in text.lstrip("﻿").splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = _cells(line) + [""] * 5
        word = cells[0]
        if not word or word == "正しい書き方" or set(word) <= set("-: "):
            continue
        mistakes = tuple(m.strip() for m in cells[2].replace(",", "、").split("、") if m.strip())
        entries.append(Entry(word, cells[1], mistakes, cells[3], cells[4]))
    return entries


def load(path: Path | None = None) -> list[Entry]:
    path = path or dictionary_path()
    if not path.exists():
        return []
    return parse(path.read_text(encoding="utf-8"))


def describe(entry: Entry) -> str:
    """依頼に書く 1 行。例: 山田太郎（やまだたろう、人名）聞き間違いの例: 山田多郎。営業部"""
    about = "、".join(x for x in (entry.reading, entry.kind) if x)
    line = entry.word + (f"（{about}）" if about else "")
    if entry.mistakes:
        line += f" 聞き間違いの例: {'、'.join(entry.mistakes)}"
    if entry.note:
        line += f"。{entry.note}"
    return line
