"""Gemini メモの「文字起こし」（書き出したテキスト）から、話者に実名を付ける手がかりを取る。

Gemini の文字起こしは、30〜90 秒ごとの `HH:MM:SS` の見出しと、`表示名: 発言` の行でできている。
時刻の起点が録音とずれることがあるので、時刻ではなく文字の並びで突き合わせる。
議事録づくりでは、音声認識の誤りを直す手がかりにも使う（gemini.json）。
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

from meeting.text import normalize

_TIME = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$")
_LINE = re.compile(r"^\s*([^:：]{1,40}?)\s*[:：]\s*(.+?)\s*$")
# 文字起こしの部分の見出し（「📖 文字起こし」など）。メモには前に要約や次のステップが付いている
_TRANSCRIPT_HEAD = re.compile(r"^\W*(文字起こし|transcript)\W*$", re.IGNORECASE)
# 要約の箇条書き（「* 見出し: 内容」「* [The group] …」）。文字起こしの発言は箇条書きにならない
_BULLET = re.compile(r"^\s*[*\-・•●◦▪]")
# 表示名ではない、メモの見出しや注記
_NOT_NAMES = {"注", "注意", "メモ", "概要", "詳細", "要約", "note", "notes", "summary", "details"}
# 突き合わせに使う、一致した文字の並びの最短の長さ
MIN_MATCH = 6
# 一度に比べる長さと、相手側で前後に見る幅（文字数）
CHUNK = 1000
WINDOW = 3000
# 会議フォルダに残す、録音の時刻に合わせた Gemini の文字起こし
GEMINI_JSON = "gemini.json"
# 発言 1 つが誰のものかを決めるのに要る、いちばん多い表示名の割合と文字数
UTTERANCE_MIN_SHARE = 0.6
UTTERANCE_MIN_CHARS = 10


@dataclass(frozen=True)
class Line:
    time_sec: float | None
    name: str
    text: str


def transcript_part(text: str) -> list[str]:
    """メモの書き出しのうち、文字起こしの部分の行。見出しが無ければ全部。"""
    rows = text.lstrip("\ufeff").splitlines()
    heads = [i for i, row in enumerate(rows) if _TRANSCRIPT_HEAD.match(row.strip())]
    return rows[heads[-1] + 1 :] if heads else rows


def parse(text: str) -> list[Line]:
    """`表示名: 発言` の行を取り出す。見出しの時刻があれば付ける。"""
    lines = []
    current = None
    for raw in transcript_part(text):
        if m := _TIME.match(raw):
            h, mnt, sec = m.groups()
            current = int(h) * 3600 + int(mnt) * 60 + int(sec) if sec else int(h) * 60 + int(mnt)
            continue
        if _BULLET.match(raw):
            continue
        if m := _LINE.match(raw):
            name, said = m.groups()
            name = name.strip()
            # URL、数字だけのもの（時刻の切れ端）、「注:」のような見出しは発言として扱わない
            if (
                name.lower().startswith("http")
                or not normalize(name).strip("0123456789")
                or name.lower() in _NOT_NAMES
                or not normalize(said)
            ):
                continue
            lines.append(Line(current, name, said))
    return lines


def speakers(lines: list[Line], min_count: int = 2) -> list[str]:
    """名前の手がかりにする表示名。多く話した順。1 回しか出ない名前は、要約の見出しの
    取り違え（「議題名: 内容」の行）のことがあるので外す。"""
    counts = Counter(line.name for line in lines)
    return [name for name, n in counts.most_common() if n >= min_count]


def looks_like_transcript(lines: list[Line]) -> bool:
    """発言の行が十分にあり、名前が何度も出てくるなら、文字起こしとみなす。"""
    if len(lines) < 5:
        return False
    names = {line.name for line in lines}
    return len(names) <= len(lines) / 2


def _matches(ours: str, theirs: str):
    """2 つの文字列で一致した並び (こちらの位置, 相手の位置, 長さ)。短すぎる一致は捨てる。"""
    if not ours or not theirs:
        return
    # 全体を一度に比べると遅いので、こちらを少しずつ区切り、相手側は同じ割合の位置の前後だけと比べる
    ratio = len(theirs) / len(ours)
    for a0 in range(0, len(ours), CHUNK):
        chunk = ours[a0 : a0 + CHUNK]
        center = int(a0 * ratio)
        b0 = max(0, center - WINDOW)
        window = theirs[b0 : center + len(chunk) + WINDOW]
        matcher = SequenceMatcher(None, chunk, window, autojunk=False)
        for a, b, size in matcher.get_matching_blocks():
            if size >= MIN_MATCH:
                yield a0 + a, b0 + b, size


def vote(utterances, lines: list[Line]) -> dict[str, dict[str, int]]:
    """話者ごとに、文字の並びが一致した Gemini の表示名と、その文字数。"""
    return _vote(((u.speaker, u.text) for u in utterances), lines)


def utterance_names(utterances, lines: list[Line]) -> dict[int, str]:
    """発言ごとに、Gemini の文字起こしで誰の発言か分かるものの表示名。キーは発言の番号。"""
    votes = _vote(((i, u.text) for i, u in enumerate(utterances)), lines)
    best = best_names(votes, UTTERANCE_MIN_SHARE, UTTERANCE_MIN_CHARS)
    return {i: name for i, (name, _, ok) in best.items() if ok}


def _vote(items, lines: list[Line]) -> dict:
    """(持ち主, 文字) ごとに、文字の並びが一致した Gemini の表示名と、その文字数。"""
    ours, our_owner = _flatten(items)
    theirs, their_owner = _flatten((line.name, line.text) for line in lines)
    votes: dict = defaultdict(lambda: defaultdict(int))
    for a, b, size in _matches(ours, theirs):
        for k in range(size):
            votes[our_owner[a + k]][their_owner[b + k]] += 1
    return {owner: dict(names) for owner, names in votes.items()}


def line_times(lines: list[Line]) -> list[float | None]:
    """発言ごとのおおよその時刻。見出しの時刻から次の見出しまでを、文字数で割り振る。"""
    heads = sorted({line.time_sec for line in lines if line.time_sec is not None})
    times: list[float | None] = []
    for time, group in _groups(lines):
        if time is None:
            times += [None] * len(group)
            continue
        later = [h for h in heads if h > time]
        span = (later[0] if later else time + 60.0) - time
        total = sum(len(normalize(line.text)) for line in group) or 1
        done = 0
        for line in group:
            times.append(time + span * done / total)
            done += len(normalize(line.text))
    return times


def _groups(lines: list[Line]):
    """同じ見出しの下の発言をまとめる。"""
    group: list[Line] = []
    for line in lines:
        if group and line.time_sec != group[-1].time_sec:
            yield group[0].time_sec, group
            group = []
        group.append(line)
    if group:
        yield group[0].time_sec, group


def estimate_offset(utterances, lines: list[Line]) -> float:
    """Gemini の時刻に足すと録音の時刻になる秒数。文字の並びが一致した所の、時刻の差の中央値。"""
    ours, our_owner = _flatten((i, u.text) for i, u in enumerate(utterances))
    theirs, their_owner = _flatten((i, line.text) for i, line in enumerate(lines))
    times = line_times(lines)
    diffs = []
    for a, b, size in _matches(ours, theirs):
        u, t = utterances[our_owner[a]], times[their_owner[b]]
        if t is not None:
            diffs += [u.start - t] * size
    return statistics.median(diffs) if diffs else 0.0


def align(lines: list[Line], utterances) -> tuple[float, list[Line]]:
    """発言ごとの時刻を、録音の時刻に合わせる。(ずれの秒数, 合わせた発言)。"""
    offset = estimate_offset(utterances, lines)
    aligned = [
        Line(None if t is None else round(t + offset, 1), line.name, line.text)
        for line, t in zip(lines, line_times(lines), strict=True)
    ]
    return round(offset, 1), aligned


def save(meeting_dir: Path, text: str, utterances) -> list[Line]:
    """Gemini の文字起こしを、時刻を録音に合わせて会議フォルダに残す。文字起こしでなければ何もしない。"""
    lines = parse(text)
    if not looks_like_transcript(lines):
        return []
    offset, aligned = align(lines, utterances)
    data = {"schema": 1, "offset_sec": offset, "lines": [asdict(x) for x in aligned]}
    (meeting_dir / GEMINI_JSON).write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return aligned


def load(meeting_dir: Path) -> list[Line]:
    path = meeting_dir / GEMINI_JSON
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Line(x["time_sec"], x["name"], x["text"]) for x in data.get("lines", [])]


def _flatten(items) -> tuple[str, list]:
    """発言をつなげた文字列と、各文字の持ち主（話者や発言の番号）。"""
    chars: list[str] = []
    owner: list = []
    for who, text in items:
        t = normalize(text)
        chars.append(t)
        owner.extend([who] * len(t))
    return "".join(chars), owner


def best_names(votes: dict[str, dict[str, int]], min_share: float = 0.6, min_chars: int = 30):
    """話者ごとの (いちばん多い表示名, その割合)。割合と文字数が足りれば自信ありとする。"""
    result = {}
    for speaker, names in votes.items():
        total = sum(names.values())
        name, count = max(names.items(), key=lambda kv: kv[1])
        share = count / total
        result[speaker] = (name, share, share >= min_share and count >= min_chars)
    return result
