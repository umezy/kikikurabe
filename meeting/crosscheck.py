"""同じ録音をほかのモデルでも文字にしたもの（突き合わせ用）を Claude に見比べてもらい、発言録の誤りを減らす。

音声認識はモデルごとに間違え方が違うので、いくつかを見比べると、どれか 1 つより実際の言葉に近づく
（10/15 の会議では、Parakeet だけの誤り率 21% が、Qwen3-ASR 1.7B・0.6B との突き合わせで 11%。
docs/asr-comparison.md）。
発言の区切り・話者・時刻は発言録のままにして、発言ごとの文字だけを書き直してもらう。
"""

from __future__ import annotations

from meeting.transcript import clock

# 会議を区切って頼む。長すぎると発言を読み飛ばしやすく、答えも長くなる
CHUNK_SEC = 300
# 区間の端の発言の分も見比べられるように、候補は区間の前後を広めに渡す
MARGIN_SEC = 15

_ABOUT = """次の発言録（transcript）は、会議の録音を音声認識で文字にし、話者を分けたものです。
発言ごとに番号・時刻・話者が付いています。候補（candidate）は、同じ録音を別々の音声認識で文字にしたものです。
候補の区切り方は発言録と違いますが、時刻はほぼ合っています。どれにも聞き間違いがあり、間違え方はそれぞれ違います。"""

PROMPT = """音声は聞けないので、発言録と候補の一致、前後の文脈、日本語として自然か、用語や固有名詞の一貫性から、
発言録の発言ごとに、実際に話された言葉としていちばん確からしい文字を書いてください。
- 発言の区切りと話者は変えません。各発言には、その発言の時刻に話された言葉だけを書きます。
- 発言録にも候補にも無い言葉を、推測で足しません。
- 言いよどみ（えー、あのー など）は書かなくてかまいません。話者名や時刻は書きません。
- 候補は区間の前後に少しはみ出しています。発言録に無い時間の言葉は書きません。

次の形の JSON だけを出力してください（説明は不要）。発言録のすべての発言について書きます。
{"texts": {"u12": "その発言の文字", "u13": "…"}}"""


def prompt(utterances, texts: list[str], names: dict[str, str], cross: list[dict], indices) -> str:
    """区間の発言と、同じ時間の候補の文字。候補はモデルの名前を伏せて番号で呼ぶ。"""
    start = utterances[indices[0]].start - MARGIN_SEC
    end = max(utterances[i].end for i in indices) + MARGIN_SEC
    lines = [_ABOUT, "", "<transcript>"]
    for i in indices:
        u = utterances[i]
        speaker = names.get(u.speaker, u.speaker)
        lines.append(f"[u{i} {clock(u.start)}〜{clock(u.end)}] {speaker}: {texts[i]}")
    lines.append("</transcript>")
    for k, c in enumerate(cross, 1):
        lines.append(f'<candidate id="{k}">')
        for s in c["segments"]:
            if s["end"] >= start and s["start"] <= end and s["text"].strip():
                lines.append(f"[{clock(s['start'])}〜{clock(s['end'])}] {s['text']}")
        lines.append("</candidate>")
    return "\n".join(lines + ["", PROMPT])


def apply(texts: list[str], answer: dict, indices) -> list[str]:
    """答えのうち、区間の発言を指していて、文字が空でないものだけを使う。"""
    found = answer.get("texts")
    result = list(texts)
    if not isinstance(found, dict):
        return result
    for i in indices:
        value = found.get(f"u{i}")
        if isinstance(value, str) and value.strip():
            result[i] = value.strip()
    return result
