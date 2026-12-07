import json

import pytest

pytest.importorskip("numpy")

from meeting import cli, crosscheck, dictionary, gemini, handoff, minutes  # noqa: E402
from meeting.transcript import TRANSCRIPT_JSON, TRANSCRIPT_MD  # noqa: E402


def _meeting(tmp_path, second_start=10.0):
    d = tmp_path / "2026-10-15_1600_定例"
    d.mkdir()
    (d / "meeting.json").write_text(
        json.dumps({"title": "定例", "started_at": "2026-10-15T16:00:00+09:00"}), encoding="utf-8"
    )
    utterances = [
        {"start": 5.0, "end": 9.0, "speaker": "話者A", "text": "来季の予算は千二百万円です"},
        {
            "start": second_start,
            "end": 3700.0,
            "speaker": "話者B",
            "text": "クラウドの費用を確認します",
        },
    ]
    data = {"schema": 1, "sources": {}, "utterances": utterances, "names": {"話者A": "山田"}}
    (d / TRANSCRIPT_JSON).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (d / "materials.json").write_text(
        json.dumps(
            {
                "slides": [{"time": 4.0, "text": "来期予算 1,200万円"}],
                "chat": [{"time": 8, "name": "佐藤", "text": "了解"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return d


def _work(d):
    return d / handoff.WORK_DIR


def _requests(d):
    return sorted(p.name for p in _work(d).glob("*_request.md"))


def _answer(d, name, value):
    path = next(_work(d).glob(f"{name}_answer.*"), None) or (
        _work(d) / f"{name}_answer{'.md' if name == 'minutes' else '.json'}"
    )
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")


_CORRECTIONS = {
    "corrections": [
        {"id": "u0", "before": "来季", "after": "来期", "reason": "[00:00:04] の資料"},
        {"id": "u0", "before": "無い文字", "after": "x", "reason": "当たらない"},
        {"id": "u9", "before": "来季", "after": "来期", "reason": "無い発言"},
    ]
}
_MINUTES = "# 議事録: 定例\n\n## 概要\n予算を確認した。\n\n## 決定事項\n- 来期予算は 1,200 万円（[00:00:05]）"


def test_修正の依頼を書き_答えを当てて議事録を書く(tmp_path, capsys):
    d = _meeting(tmp_path)

    # 1 回目: 修正の依頼（突き合わせの候補が無いので 2 段階）
    assert cli.main(["minutes", str(d)]) == 0
    out = capsys.readouterr().out
    assert "次は「文字起こしの誤りの修正」です（2 段階のうち 1、依頼 1 件）" in out
    assert _requests(d) == ["corrections_request.md"]
    request = (_work(d) / "corrections_request.md").read_text(encoding="utf-8")
    assert str(_work(d) / "corrections_answer.json") in request
    assert request.split("---", 1)[1].strip().startswith(minutes._ROLE)
    assert "[u0 00:00:05] 山田: 来季の予算は千二百万円です" in request
    assert "来期予算 1,200万円" in request and "佐藤: 了解" in request
    assert minutes._CORRECTIONS_PROMPT in request
    assert "<gemini>" not in request and "<dictionary>" not in request

    # 答えが無ければ進まない
    assert cli.main(["minutes", str(d)]) == 1
    assert "答えが 1 件中 1 件まだありません" in capsys.readouterr().out

    # 2 回目: 修正を当て、議事録の依頼
    _answer(d, "corrections", "```json\n" + json.dumps(_CORRECTIONS, ensure_ascii=False) + "\n```")
    assert cli.main(["minutes", str(d)]) == 0
    out = capsys.readouterr().out
    assert "次は「議事録」です（2 段階のうち 2、依頼 1 件）" in out
    assert "**山田**: 来期の予算は千二百万円です" in (d / TRANSCRIPT_MD).read_text(encoding="utf-8")
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert data["utterances"][0]["original_text"] == "来季の予算は千二百万円です"
    assert "original_text" not in data["utterances"][1]
    assert [c["after"] for c in data["corrections"]] == ["来期"]
    assert "| 00:00:05 | 山田 | 来季 | 来期 | [00:00:04] の資料 |" in (
        d / "corrections.md"
    ).read_text(encoding="utf-8")
    request = (_work(d) / "minutes_request.md").read_text(encoding="utf-8")
    assert "[u0 00:00:05] 山田: 来期の予算は千二百万円です" in request
    assert minutes._MINUTES_PROMPT in request

    # 3 回目: 議事録を書き、work フォルダを消す
    _answer(d, "minutes", _MINUTES)
    assert cli.main(["minutes", str(d)]) == 0
    assert "議事録を書きました" in capsys.readouterr().out
    md = (d / "minutes.md").read_text(encoding="utf-8")
    assert md.startswith("# 議事録: 定例\n\n- 日時: 2026-10-15 16:00〜17:01\n")
    assert md.count("# 議事録: 定例") == 1
    assert "- 参加者（発言のあった人）: 山田、ほか名前の分からない話者 1 人\n\n## 概要" in md
    assert "話者B" not in md.split("## 概要")[0]
    assert "## 決定事項\n- 来期予算は 1,200 万円（[00:00:05]）" in md
    assert "作成: Claude（ききくらべ スキル）。文字起こしの修正 1 か所（corrections.md）。" in md
    assert not _work(d).exists()


def test_読めない答えは書き直してもらい_force_なら飛ばす(tmp_path, capsys):
    d = _meeting(tmp_path)
    cli.main(["minutes", str(d)])
    _answer(d, "corrections", "直すところはありません")

    assert cli.main(["minutes", str(d)]) == 1
    out = capsys.readouterr().out
    assert (
        "読めない答えが 1 件あります" in out and "corrections_answer.json: JSON がありません" in out
    )

    assert cli.main(["minutes", str(d), "--force"]) == 0
    assert "次は「議事録」です" in capsys.readouterr().out
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert data["utterances"][0]["text"] == "来季の予算は千二百万円です"

    # 議事録の答えは --force でも飛ばさない
    _answer(d, "minutes", "議事録です")
    assert cli.main(["minutes", str(d), "--force"]) == 1
    assert "見出し" in capsys.readouterr().out


def test_区間ごとに_Gemini_の近くの発言と辞書を付けて修正を頼む(tmp_path, capsys):
    d = _meeting(tmp_path, second_start=700.0)
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    data["utterances"][1]["end"] = 705.0
    (d / TRANSCRIPT_JSON).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    lines = [
        {"time_sec": 6.0, "name": "山田", "text": "来期の予算は1200万円です"},
        {"time_sec": 702.0, "name": "鈴木", "text": "クラウドの費用を確認します"},
        {"time_sec": 2000.0, "name": "鈴木", "text": "遠く離れた発言"},
    ]
    (d / gemini.GEMINI_JSON).write_text(
        json.dumps({"schema": 1, "offset_sec": 0, "lines": lines}, ensure_ascii=False),
        encoding="utf-8",
    )
    dictionary.dictionary_path().write_text(
        "| 正しい書き方 | 読み | よくある聞き間違い | 種類 | メモ |\n|---|---|---|---|---|\n"
        "| クラウド費 | くらうどひ | 暗うど費、蔵うど費 | 用語 | 月次で報告 |\n| | | | | |\n",
        encoding="utf-8",
    )

    cli.main(["minutes", str(d)])

    assert _requests(d) == ["corrections01_request.md", "corrections02_request.md"]
    first = (_work(d) / "corrections01_request.md").read_text(encoding="utf-8")
    second = (_work(d) / "corrections02_request.md").read_text(encoding="utf-8")
    assert "（文字起こしの誤りの修正 1/2）" in first
    assert "[u1 " not in first and "[u0 " not in second
    assert "[00:00:06] 山田: 来期の予算は1200万円です" in first
    assert "クラウドの費用" not in first.split("<gemini>")[1].split("</gemini>")[0]
    assert "[00:11:42] 鈴木: クラウドの費用を確認します" in second
    assert "遠く離れた発言" not in first + second
    entry = "クラウド費（くらうどひ、用語） 聞き間違いの例: 暗うど費、蔵うど費。月次で報告"
    assert f"<dictionary>\n{entry}\n</dictionary>" in first

    # 答えが 1 件だけなら、足りないものだけ挙げる
    _answer(d, "corrections01", {"corrections": []})
    assert cli.main(["minutes", str(d)]) == 1
    out = capsys.readouterr().out
    assert (
        "corrections02_request.md" in out
        and "corrections01_request.md" not in out.split("まだありません")[1]
    )


def test_ほかのモデルの文字起こしと突き合わせてから直す(tmp_path, capsys):
    d = _meeting(tmp_path, second_start=400.0)
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    data["utterances"][1]["end"] = 405.0
    data["cross_check"] = [
        {
            "engine": "qwen3-asr",
            "segments": [
                {"start": 4.5, "end": 9.0, "text": "来季の予算は千二百万円です"},
                {"start": 400.0, "end": 405.0, "text": "クラウドの費用を確認します"},
                {"start": 1000.0, "end": 1001.0, "text": "遠く離れた発言"},
            ],
        },
        {
            "engine": "reazonspeech-k2",
            "segments": [{"start": 5.0, "end": 9.0, "text": "来季の予算は1200万円です"}],
        },
    ]
    (d / TRANSCRIPT_JSON).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    assert cli.main(["minutes", str(d)]) == 0
    assert (
        "次は「文字起こしの突き合わせ」です（3 段階のうち 1、依頼 2 件）" in capsys.readouterr().out
    )
    first = (_work(d) / "crosscheck01_request.md").read_text(encoding="utf-8")
    second = (_work(d) / "crosscheck02_request.md").read_text(encoding="utf-8")
    assert "[u0 00:00:05〜00:00:09] 山田: 来季の予算は千二百万円です" in first
    assert '<candidate id="2">\n[00:00:05〜00:00:09] 来季の予算は1200万円です' in first
    assert "クラウドの費用" not in first and "クラウドの費用" in second
    assert "遠く離れた発言" not in first + second and "qwen3-asr" not in first
    assert crosscheck.PROMPT in first

    texts = {"u0": "来季の予算は1200万円です", "u1": "区間の外の発言は使わない"}
    _answer(d, "crosscheck01", {"texts": texts})
    _answer(d, "crosscheck02", {"texts": {}})
    assert cli.main(["minutes", str(d)]) == 0
    assert "次は「文字起こしの誤りの修正」です（3 段階のうち 2" in capsys.readouterr().out
    fix = (_work(d) / "corrections_request.md").read_text(encoding="utf-8")
    assert "[u0 00:00:05] 山田: 来季の予算は1200万円です" in fix

    _answer(d, "corrections", _CORRECTIONS)
    cli.main(["minutes", str(d)])
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert [u["text"] for u in data["utterances"]] == [
        "来期の予算は1200万円です",
        "クラウドの費用を確認します",
    ]
    assert data["utterances"][0]["original_text"] == "来季の予算は千二百万円です"
    assert (
        "ほかの音声認識（qwen3-asr、reazonspeech-k2）の文字起こしと突き合わせて、"
        "発言 2 件のうち 1 件の文字を直しました。"
    ) in (d / "corrections.md").read_text(encoding="utf-8")
    _answer(d, "minutes", _MINUTES)
    cli.main(["minutes", str(d)])
    md = (d / "minutes.md").read_text(encoding="utf-8")
    assert "突き合わせで直した発言 1 件、文字起こしの修正 1 か所" in md

    # 作り直すときも、音声認識のままの文字から突き合わせる
    capsys.readouterr()
    assert cli.main(["minutes", str(d)]) == 0
    first = (_work(d) / "crosscheck01_request.md").read_text(encoding="utf-8")
    assert "山田: 来季の予算は千二百万円です" in first


def test_restart_で始め直す(tmp_path, capsys):
    d = _meeting(tmp_path)
    cli.main(["minutes", str(d)])
    _answer(d, "corrections", {"corrections": []})
    cli.main(["minutes", str(d)])
    assert _requests(d) == ["minutes_request.md"]

    assert cli.main(["minutes", str(d), "--restart"]) == 0
    assert _requests(d) == ["corrections_request.md"]
    assert not (_work(d) / "corrections_answer.json").exists()


def test_minutes_の_gemini_を手がかりとして残す(tmp_path, capsys):
    d = _meeting(tmp_path)
    text = "\n".join(
        ["00:00:00"]
        + [f"{who}: {said}" for who, said in [("山田", "来期の予算は千二百万円です")] * 3]
        + [f"{who}: {said}" for who, said in [("鈴木", "クラウドの費用を確認します")] * 3]
    )
    path = tmp_path / "gemini.txt"
    path.write_text(text, encoding="utf-8")

    assert cli.main(["minutes", str(d), "--gemini", str(path)]) == 0
    saved = gemini.load(d)
    assert len(saved) == 6 and saved[0].name == "山田"
    assert "手がかりとして残しました" in capsys.readouterr().err
    assert "<gemini>" in (_work(d) / "corrections_request.md").read_text(encoding="utf-8")


def test_minutes_は発言録が無ければエラー(tmp_path, capsys):
    assert cli.main(["minutes", str(tmp_path)]) == 1
    assert "発言録がまだありません" in capsys.readouterr().err


def test_辞書の表を読む(tmp_path):
    words = dictionary.parse(
        "# 辞書\n\n| 正しい書き方 | 読み | よくある聞き間違い | 種類 | メモ |\n"
        "|---|---|---|---|---|\n| 斉藤 | さいとう | 斎藤, 齋藤 | 人名 | |\n| Example | えぐざんぷる | | 製品 | |\n"
    )
    assert words == [
        dictionary.Entry("斉藤", "さいとう", ("斎藤", "齋藤"), "人名", ""),
        dictionary.Entry("Example", "えぐざんぷる", (), "製品", ""),
    ]
    assert dictionary.describe(words[1]) == "Example（えぐざんぷる、製品）"
    assert dictionary.load(tmp_path / "missing.md") == []


def test_参加者には名前の分かった人だけを並べる():
    from meeting.transcript import SELF_SPEAKER, UNKNOWN_SPEAKER, Utterance

    utterances = [
        Utterance(0, 1, "話者A", "a"),
        Utterance(1, 2, "話者B", "b"),
        Utterance(2, 3, SELF_SPEAKER, "c"),
        Utterance(3, 4, UNKNOWN_SPEAKER, "d"),
        Utterance(4, 5, "話者C", "e"),
        Utterance(5, 6, "話者D", "f"),
    ]
    names = {"話者A": "山田", "話者C": "山田", "話者D": ""}
    assert minutes.participant_names(utterances, names) == (["山田", SELF_SPEAKER], 2)
