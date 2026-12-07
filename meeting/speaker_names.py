"""名前の付いていない話者の一覧と、スキルの Claude（やユーザー）が決めた名前を付けること。

`meeting process` は、確かな名前（Gemini・保存済みの声）だけを確認なしで付け、残りの候補を
transcript.json の name_suggestions に残す。スキルの Claude はこの一覧と発言録の呼びかけ・名乗りから
名前を推し量り、分からなければユーザーに聞いて、`meeting names 会議フォルダ --set 話者C=山田` で付ける。
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

from meeting import naming, transcript
from meeting.transcript import SELF_SPEAKER, UNKNOWN_SPEAKER, Utterance, clock

SUGGESTIONS_KEY = "name_suggestions"
# 一覧に出す、話者ごとの発言の数と、1 つの発言の長さの上限
EXAMPLES = 3
MAX_CHARS = 120


class AssignError(Exception):
    """名前を付けられないときのエラー。"""


def save_suggestions(meeting_dir: Path, suggestions: dict) -> None:
    """名前を付けなかった話者の候補を、transcript.json に残す。"""
    data = json.loads((meeting_dir / transcript.TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    data[SUGGESTIONS_KEY] = {
        sp: {k: v for k, v in asdict(s).items() if k not in ("speaker", "confident")}
        for sp, s in suggestions.items()
    }
    _write(meeting_dir, data)


def _write(meeting_dir: Path, data: dict) -> None:
    (meeting_dir / transcript.TRANSCRIPT_JSON).write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


def unnamed(data: dict, utterances: list[Utterance]) -> list[str]:
    """名前の付いていない話者。本人と話者不明は除く。"""
    names = data.get("names", {})
    return [sp for sp in naming.speakers_to_name(utterances) if not names.get(sp)]


def _short(text: str) -> str:
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "…"


def describe(meeting_dir: Path) -> str:
    """名前の付いていない話者ごとに、話した量、候補、発言の例とその直前の発言を書く。"""
    data, utterances = naming.load(meeting_dir)
    names = data.get("names", {})
    left = unnamed(data, utterances)
    if not left:
        return "名前の付いていない話者はいません。"
    suggestions = data.get(SUGGESTIONS_KEY, {})
    turns = transcript.merge(
        [Utterance(u.start, u.end, names.get(u.speaker, u.speaker), u.text) for u in utterances]
    )
    lines = [
        f"名前の付いていない話者が {len(left)} 人います（transcript.md では「{left[0]}」などのまま）。"
    ]
    for sp in left:
        mine = [i for i, u in enumerate(turns) if u.speaker == sp]
        seconds = sum(turns[i].end - turns[i].start for i in mine)
        lines += [
            "",
            f"## {sp}（発言 {len(mine)} 件、計 {int(seconds // 60)} 分 {int(seconds % 60)} 秒）",
        ]
        s = suggestions.get(sp, {})
        if s.get("name"):
            lines.append(f"候補: {s['name']}（{s.get('source', '')}: {s.get('detail', '')}）")
        others = [c for c in s.get("candidates", []) if c and c != s.get("name")]
        if others:
            lines.append(f"ほかに出てきた名前: {'、'.join(others[:10])}")
        longest = sorted(mine, key=lambda i: len(turns[i].text), reverse=True)[:EXAMPLES]
        for i in sorted(longest):
            if i > 0:
                before = turns[i - 1]
                lines.append(f"  [{clock(before.start)}] {before.speaker}: {_short(before.text)}")
            lines.append(f"→ [{clock(turns[i].start)}] {sp}: {_short(turns[i].text)}")
    first_turn = clock(next(u.start for u in turns if u.speaker == left[0]))
    lines += [
        "",
        f'名前を付けるときは: meeting names "{meeting_dir}" --set "{left[0]}=名前"'
        "（複数なら --set を並べる。名前を空にすると外す）",
        "何人かの発言が混ざっている話者は、発言ごとに時刻で付ける:"
        f' --set "{first_turn}=名前"（transcript.md の [時刻] の発言 1 つだけを、その人の発言にする）',
    ]
    return "\n".join(lines)


def parse_assignments(items: list[str]) -> dict[str, str]:
    """["話者C=山田", …] → {"話者C": "山田"}。"""
    result = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise AssignError(f"--set は「話者C=山田」の形で書いてください: {item}")
        result[key.strip()] = value.strip()
    return result


_TIME_KEY = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})$")


def parse_time(key: str) -> float | None:
    """「00:12:34」「12:34」→ 秒。時刻の形でなければ None。"""
    m = _TIME_KEY.match(key.strip())
    if not m:
        return None
    h, mnt, sec = m.groups()
    return int(h or 0) * 3600 + int(mnt) * 60 + int(sec)


def _turn_at(utterances: list[Utterance], names: dict[str, str], sec: float) -> list[int]:
    """transcript.md でその時刻に始まる（無ければその時刻を含む）発言の、元の発言の番号。"""
    shown = [
        Utterance(u.start, u.end, names.get(u.speaker) or u.speaker, u.text) for u in utterances
    ]
    groups = transcript.turn_groups(shown)
    for group in groups:
        if int(utterances[group[0]].start) == int(sec):
            return group
    for group in groups:
        if utterances[group[0]].start <= sec < utterances[group[-1]].end:
            return group
    return []


def _label_for(name: str, names: dict[str, str], labels: list[str]) -> str:
    """その名前（か話者のラベル）の発言を入れる話者。いなければ新しい話者を作る。"""
    if not name:
        return UNKNOWN_SPEAKER
    if name in labels or name == SELF_SPEAKER:
        return name
    same = [sp for sp in labels if names.get(sp) == name]
    if same:
        return same[0]
    used = set(labels) | set(names)
    k = 0
    while f"話者{transcript.letter(k)}" in used:
        k += 1
    label = f"話者{transcript.letter(k)}"
    names[label] = name
    return label


def assign(
    meeting_dir: Path,
    assignments: dict[str, str],
    threads: int = 1,
    log=lambda message: print(message, file=sys.stderr),
) -> dict[str, str]:
    """名前を付けて発言録を書き直し、名前の付いた人の声の特徴を保存し直す。

    キーは話者のラベル（話者C）か、いま付いている名前（付け直すとき）。値が空なら名前を外す。
    キーが時刻（transcript.md の [00:12:34]）なら、その発言 1 つだけをその人の発言にする
    （何人かの発言が混ざった話者を分けるとき）。値が空なら、その発言を話者不明にする。
    """
    data, utterances = naming.load(meeting_dir)
    names = dict(data.get("names", {}))
    changed = []
    for key, value in assignments.items():
        labels = naming.speakers_to_name(utterances)
        sec = parse_time(key)
        if sec is not None:
            group = _turn_at(utterances, names, sec)
            if not group:
                raise AssignError(f"その時刻の発言は発言録にありません: {key}")
            label = _label_for(value, names, labels)
            for i in group:
                u = utterances[i]
                utterances[i] = Utterance(u.start, u.end, label, u.text, u.words)
            changed.append(label)
            continue
        targets = [key] if key in labels else [sp for sp in labels if names.get(sp) == key]
        if not targets:
            raise AssignError(
                f"その話者は発言録にいません: {key}（いるのは {'、'.join(labels) or 'なし'}）"
            )
        for sp in targets:
            if value:
                names[sp] = value
            else:
                names.pop(sp, None)
            changed.append(sp)
    # 発言が無くなった話者の名前は外す
    present = set(u.speaker for u in utterances)
    names = {sp: n for sp, n in names.items() if sp in present}
    naming.apply(meeting_dir, names, utterances)
    data, utterances = naming.load(meeting_dir)
    suggestions = data.get(SUGGESTIONS_KEY, {})
    for sp in list(suggestions):
        if names.get(sp) or sp not in present:
            suggestions.pop(sp, None)
    data[SUGGESTIONS_KEY] = suggestions
    _write(meeting_dir, data)
    _remember_voices(meeting_dir, data, utterances, names, threads, log)
    return names


def _remember_voices(meeting_dir, data, utterances, names, threads, log) -> None:
    """この会議で名前の付いた人の声の特徴を、付け直した名前で保存し直す。"""
    labels = [sp for sp, name in names.items() if name]
    _, _, embeddings = naming.voice_embeddings(data, utterances, labels, threads, log)
    if embeddings:
        naming.remember_voices(meeting_dir, names, embeddings, utterances, log)
