"""文字起こしの誤りを直す依頼と、議事録を書く依頼の中身（頼み方）と、答えの当て方。

依頼はスキルを動かしている Claude に渡す（handoff）。ほかのモデルでも文字にしてあれば、
まず突き合わせて発言ごとの文字を直してもらい（crosscheck）、次に会議を 10 分ずつに区切って
修正案を出してもらう（資料・チャット・Gemini の文字起こし・辞書を手がかりに）。
最後に、修正を当てた発言録から議事録を書いてもらう。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from meeting import dictionary, naming
from meeting.materials import MATERIALS_JSON
from meeting.transcript import SELF_SPEAKER, UNKNOWN_SPEAKER, clock

MINUTES_MD = "minutes.md"
CORRECTIONS_MD = "corrections.md"

# 修正案は会議を区切って頼む。長い会議でも答えが途中で切れないように
CHUNK_SEC = 600
# Gemini の文字起こしは、時刻の合わせ方の誤差を見込んで、区間の前後を広めに渡す
GEMINI_MARGIN_SEC = 60

_ROLE = """あなたは日本語の会議の議事録係です。発言録は手元の音声認識で自動に作ったもので、
同音異義語、固有名詞、専門用語、数字の聞き間違いが含まれます。話者の名前も自動で付けたものです。
画面に出た資料の文字（OCR）とチャットは、用語や数字を確かめる手がかりとして使ってください。
Gemini の文字起こし（gemini）があれば、同じ会議を別の仕組みで文字にしたものです。発言録とは間違え方が違いますが、
言い回しを整えたり省いたりしていることがあり、時刻も前後に少しずれます。
辞書（dictionary）があれば、よく出る人名・社名・製品名・用語の正しい書き方と、よくある聞き間違いです。
書かれていないことを推測で補わないでください。"""

_CORRECTIONS_PROMPT = """上の発言録の、音声認識の誤りを直す案を出してください。
- 直すのは、資料・チャット・Gemini の文字起こし・辞書・前後の文脈から正しい形がはっきり分かる誤りだけです（聞き間違えた語、用語、固有名詞、数字、同音異義語など）。
- Gemini の文字起こしと食い違うところは、音の似た語の聞き間違いか、資料・チャット・前後の文脈と合うのはどちらかで判断し、発言録の方が誤っているときだけ直します。
- 言い回しや文法、口ぐせ、言いよどみは直しません。Gemini が言い回しを整えたり省いたりしただけの違いも直しません。
- before は、その発言の中にある文字をそのまま、短く（直す語とその前後数文字）書いてください。
- 確信が持てないものは含めないでください。

次の形の JSON だけを出力してください（説明は不要）。直す所が無ければ corrections は空の配列にします。
{"corrections": [{"id": "発言の番号（u12 など）", "before": "直す部分の文字そのまま", "after": "直したあとの文字", "reason": "根拠を一文で（資料の時刻、チャット、辞書、前後の文脈など）"}]}"""

_MINUTES_PROMPT = """上の発言録から議事録を書いてください。音声認識の誤りは、分かるものは直してあります。
「話者G」のような名前の付いていない話者と「話者不明」は、誰の発言か分からないものです（何人かの発言が混ざっていることもあります）。
発言を挙げるときはそのまま「話者G」と書き、別の人の名前を当てはめないでください。ToDo の担当にもしないでください（発言の中で担当の名前がはっきり言われていれば、その名前を書きます）。

次の見出しと形をそのまま使い、Markdown だけを出力してください（前置きや締めの言葉は不要）。

## 概要
会議の目的と結論を 3〜5 文で。

## 議題ごとの議論
### 1. 議題名（[開始時刻]〜[終了時刻]）
- 主な発言と論点を箇条書きで。誰の発言かを名前で、根拠の時刻を [HH:MM:SS] で添える。

## 決定事項
- 決まったこと（[HH:MM:SS]）。無ければ「なし」。

## ToDo
| 担当 | 内容 | 期限 | 根拠 |
|---|---|---|---|
担当や期限が発言に無ければ「未定」と書く。根拠は [HH:MM:SS]。無ければ表の代わりに「なし」。

## 保留事項
- 結論が出ずに持ち越したこと（[HH:MM:SS]）。無ければ「なし」。

## 要確認事項
- 聞き取れない所、発言どうしの食い違い、資料と発言の数字の違い、未確定の数値など（[HH:MM:SS]）。無ければ「なし」。"""


@dataclass(frozen=True)
class Correction:
    id: str
    before: str
    after: str
    reason: str
    speaker: str = ""
    time: float = 0.0


def load(meeting_dir: Path):
    """(meeting.json, transcript.json, 発言, 話者 → 名前, 資料とチャット)。"""
    manifest = json.loads((meeting_dir / "meeting.json").read_text(encoding="utf-8"))
    data, utterances = naming.load(meeting_dir)
    names = data.get("names", {})
    materials = {}
    if (meeting_dir / MATERIALS_JSON).exists():
        materials = json.loads((meeting_dir / MATERIALS_JSON).read_text(encoding="utf-8"))
    return manifest, data, utterances, names, materials


def context_text(
    utterances,
    names: dict[str, str],
    materials: dict,
    texts: list[str] | None = None,
    indices=None,
    gemini_lines=(),
    words: list[dictionary.Entry] | None = None,
) -> str:
    """Claude に渡す前置き。発言には番号を付けて、修正案から指せるようにする。

    texts は直したあとの発言の文字、indices は送る発言の番号（省くと全部）、words は辞書。
    """
    texts = texts or [u.text for u in utterances]
    lines = ["<transcript>"]
    for i in range(len(utterances)) if indices is None else indices:
        u = utterances[i]
        lines.append(f"[u{i} {clock(u.start)}] {names.get(u.speaker, u.speaker)}: {texts[i]}")
    lines.append("</transcript>")
    if gemini_lines:
        lines.append("<gemini>")
        for g in gemini_lines:
            stamp = "" if g.time_sec is None else f"[{clock(g.time_sec)}] "
            lines.append(f"{stamp}{g.name}: {g.text}")
        lines.append("</gemini>")
    slides = materials.get("slides", [])
    if slides:
        lines.append("<slides>")
        for s in slides:
            lines += [f"[{clock(s['time'])}]", s["text"], ""]
        lines.append("</slides>")
    chat = materials.get("chat", [])
    if chat:
        lines.append("<chat>")
        for m in chat:
            lines.append(f"[{clock(m['time'])}] {m['name']}: {m['text']}")
        lines.append("</chat>")
    if words:
        lines.append("<dictionary>")
        lines += [dictionary.describe(w) for w in words]
        lines.append("</dictionary>")
    return "\n".join(lines)


def corrections_prompt(utterances, names, materials, texts, indices, gemini_lines, words) -> str:
    """区間の発言の修正案を頼む。Gemini の文字起こしは区間の前後のものだけを付ける。"""
    start, end = utterances[indices[0]].start, utterances[indices[-1]].end
    near = gemini_near(gemini_lines, start, end, first=indices[0] == 0)
    context = context_text(
        utterances, names, materials, texts=texts, indices=indices, gemini_lines=near, words=words
    )
    return _ROLE + "\n\n" + context + "\n\n" + _CORRECTIONS_PROMPT


def minutes_prompt(utterances, names, materials, texts, words) -> str:
    """直した発言録の全部から、議事録を書くよう頼む。"""
    context = context_text(utterances, names, materials, texts=texts, words=words)
    return _ROLE + "\n\n" + context + "\n\n" + _MINUTES_PROMPT


def gemini_near(lines, start: float, end: float, first: bool):
    """区間の前後に当たる Gemini の発言。時刻の無い発言は最初の区間に入れる。"""
    return [
        g
        for g in lines
        if (g.time_sec is None and first)
        or (
            g.time_sec is not None
            and start - GEMINI_MARGIN_SEC <= g.time_sec <= end + GEMINI_MARGIN_SEC
        )
    ]


def apply_corrections(utterances, proposals: list[dict], names: dict[str, str], texts=None):
    """修正案のうち、指した発言に before がそのまま含まれるものだけを当てる。texts は当てる前の文字。"""
    texts = list(texts or [u.text for u in utterances])
    applied: list[Correction] = []
    for p in proposals:
        try:
            i = int(str(p["id"]).lstrip("u"))
        except (KeyError, ValueError):
            continue
        before, after = p.get("before", ""), p.get("after", "")
        if not 0 <= i < len(texts) or not before or before == after or before not in texts[i]:
            continue
        texts[i] = texts[i].replace(before, after, 1)
        u = utterances[i]
        applied.append(
            Correction(
                f"u{i}",
                before,
                after,
                p.get("reason", ""),
                names.get(u.speaker, u.speaker),
                u.start,
            )
        )
    return texts, applied


def render_corrections(
    title: str,
    corrections: list[Correction],
    cross_checked: tuple[list[str], int, int] | None = None,
) -> str:
    """cross_checked は (突き合わせたモデル, 直した発言の数, 発言の数)。"""
    lines = [f"# 修正記録: {title}", ""]
    if cross_checked:
        engines, changed, total = cross_checked
        lines += [
            f"ほかの音声認識（{'、'.join(engines)}）の文字起こしと突き合わせて、"
            f"発言 {total} 件のうち {changed} 件の文字を直しました。"
            "直す前の文字は transcript.json の original_text にあります。",
            "",
        ]
    lines += [
        "資料・チャット・Gemini の文字起こし・文脈をもとに、音声認識の誤りを次のとおり直しました。",
        "",
    ]
    if not corrections:
        lines.append("直したところはありません。")
    else:
        lines += ["| 時刻 | 話者 | 修正前 | 修正後 | 根拠 |", "|---|---|---|---|---|"]
        for c in corrections:
            cells = [clock(c.time), c.speaker, c.before, c.after, c.reason]
            lines.append("| " + " | ".join(x.replace("|", "｜") for x in cells) + " |")
    return "\n".join(lines) + "\n"


def header(manifest: dict, utterances, names: dict[str, str]) -> str:
    started = datetime.fromisoformat(manifest["started_at"])
    end = max((u.end for u in utterances), default=0.0)
    ended = started.timestamp() + end
    participants, unnamed = participant_names(utterances, names)
    who = "、".join(participants) if participants else "（なし）"
    if unnamed:
        who += f"、ほか名前の分からない話者 {unnamed} 人"
    return "\n".join(
        [
            f"# 議事録: {manifest['title']}",
            "",
            f"- 日時: {started:%Y-%m-%d %H:%M}〜{datetime.fromtimestamp(ended, started.tzinfo):%H:%M}",
            f"- 参加者（発言のあった人）: {who}",
            "",
        ]
    )


def participant_names(utterances, names: dict[str, str]) -> tuple[list[str], int]:
    """(名前の分かった参加者, 名前の付いていない話者の数)。「話者不明」は数えない。

    名前の付いていない話者（話者G など）は、何人かの発言の切れ端が混ざっていることがあるので、
    参加者として名前を並べない。
    """
    known: list[str] = []
    unnamed = 0
    for sp in dict.fromkeys(u.speaker for u in utterances):
        name = (names.get(sp) or "").strip()
        if name:
            known.append(name)
        elif sp == SELF_SPEAKER:
            known.append(SELF_SPEAKER)
        elif sp != UNKNOWN_SPEAKER:
            unnamed += 1
    return list(dict.fromkeys(known)), unnamed
