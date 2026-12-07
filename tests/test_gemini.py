import json

from meeting import gemini
from meeting.transcript import Utterance

TEXT = """00:00:00
山田: 本日は来期の予算についてご相談します
鈴木: よろしくお願いします資料を共有します
00:01:00
山田: 来期の予算は千二百万円を考えています
鈴木: クラウドの費用が増える見込みです
00:02:00
山田: では費用の内訳を確認しましょう
鈴木: 来週までに見積もりをまとめます
"""


def _ours(shift: float) -> list[Utterance]:
    lines = gemini.parse(TEXT)
    times = gemini.line_times(lines)
    return [
        Utterance(t + shift, t + shift + 5, f"話者{line.name}", line.text)
        for line, t in zip(lines, times, strict=True)
    ]


def test_見出しの間の発言に時刻を割り振る():
    times = gemini.line_times(gemini.parse(TEXT))
    assert times[0] == 0.0 and 0 < times[1] < 60
    assert times[2] == 60.0 and times[4] == 120.0


def test_録音との時刻のずれを見積もる():
    assert gemini.estimate_offset(_ours(30.0), gemini.parse(TEXT)) == 30.0
    assert gemini.estimate_offset([], gemini.parse(TEXT)) == 0.0


def test_時刻を録音に合わせて残す(tmp_path):
    saved = gemini.save(tmp_path, TEXT, _ours(30.0))

    assert saved[0] == gemini.Line(30.0, "山田", "本日は来期の予算についてご相談します")
    data = json.loads((tmp_path / gemini.GEMINI_JSON).read_text(encoding="utf-8"))
    assert data["offset_sec"] == 30.0
    assert gemini.load(tmp_path) == saved


def test_文字起こしでなければ残さない(tmp_path):
    assert gemini.save(tmp_path, "メモ: 一行だけ", _ours(0.0)) == []
    assert gemini.load(tmp_path) == []


MEMO = (
    """📝 メモ
定例 - Gemini によるメモ

概要
予算の相談をした。

詳細
* 予算の確認: 山田さんが来期の予算を説明した (00:01:00)
* [The group] 次回までに見積もりをまとめる。
注: Gemini は誤りを含むことがあります

推奨される次のステップ
- 鈴木: 見積もりをまとめる

📖 文字起こし
"""
    + TEXT
    + """00:03:00
00: 時刻の切れ端
"""
)


def test_メモの要約や箇条書きは発言として読まない():
    lines = gemini.parse(MEMO)

    assert lines == gemini.parse(TEXT)
    assert {line.name for line in lines} == {"山田", "鈴木"}


def test_見出しが無ければ全体から発言を読む():
    assert gemini.parse("\n".join(["注: メモです", TEXT])) == gemini.parse(TEXT)


def test_1_回しか出ない名前は名前の手がかりにしない():
    lines = gemini.parse(
        "文字起こし\n"
        "山田: おはようございます\n"
        "佐藤: よろしくお願いします\n"
        "山田: では始めます\n"
        "企画の提案とスケジュール: 案を 3 つ出す\n"
        "佐藤: 了解です\n"
        "山田: 次に進みます\n"
    )
    assert gemini.speakers(lines) == ["山田", "佐藤"]
    assert gemini.speakers(lines, min_count=1)[-1] == "企画の提案とスケジュール"
