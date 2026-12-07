import json
import threading
import urllib.request

import pytest

np = pytest.importorskip("numpy")

from meeting import (  # noqa: E402
    cli,
    gemini,
    naming,
    review,
    screen,
    speaker_names,
    voices,
)
from meeting.transcript import (  # noqa: E402
    SELF_SPEAKER,
    TRANSCRIPT_JSON,
    TRANSCRIPT_MD,
    Utterance,
)

# --- 声の特徴 ---


def test_声の特徴を保存して当てる(tmp_path):
    store = voices.Store(tmp_path / "profiles.json")
    store.add("山田", np.array([1.0, 0.0, 0.0]), "会議1")
    store.add("佐藤", np.array([0.0, 1.0, 0.0]), "会議1")
    store.save()

    again = voices.Store(tmp_path / "profiles.json")
    assert again.match(np.array([0.9, 0.1, 0.0])) == ("山田", pytest.approx(0.9939, abs=1e-3), True)
    name, score, ok = again.match(np.array([0.7, 0.7, 0.0]))
    assert not ok  # 2 人の真ん中は自信なし
    assert again.remove("山田") and not again.remove("山田")


def test_声の特徴は会議ごとに平均する(tmp_path, monkeypatch):
    store = voices.Store(tmp_path / "p.json")
    store.add("山田", np.array([1.0, 0.0]), "会議1")
    store.add("山田", np.array([0.0, 1.0]), "会議2")
    p = store.profiles["山田"]
    assert p.meetings == 2
    assert p.embedding == pytest.approx(np.array([0.7071, 0.7071]), abs=1e-3)

    # 同じ会議を付け直しても、二重に数えない
    store.add("山田", np.array([0.0, 1.0]), "会議2")
    assert store.profiles["山田"].meetings == 2

    # 上限を超えたら古い会議から外す
    monkeypatch.setattr(voices, "MAX_MEETINGS", 2)
    store.add("山田", np.array([0.0, 1.0]), "会議3")
    assert list(store.profiles["山田"].samples) == ["会議2", "会議3"]


def test_付け直した会議の分は外す(tmp_path):
    store = voices.Store(tmp_path / "p.json")
    store.add("山田", np.array([1.0, 0.0]), "会議1")
    store.add("山田", np.array([0.0, 1.0]), "会議2")
    store.add("佐藤", np.array([0.0, 1.0]), "会議2")
    store.forget_meeting("会議2")
    assert store.profiles["山田"].meetings == 1
    assert "佐藤" not in store.profiles


def test_話した時間が短い人の声は保存しない(tmp_path, monkeypatch):
    monkeypatch.setattr(voices, "voices_dir", lambda: tmp_path)
    us = [
        Utterance(0, 6, "A", "長めの発言"),
        Utterance(7, 13, "A", "もう一つ長めの発言"),
        Utterance(20, 21.2, "B", "お疲れ様です"),
    ]
    logged = []
    embeddings = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])}
    naming.remember_voices(
        tmp_path / "会議1", {"A": "山田", "B": "佐藤"}, embeddings, us, logged.append
    )
    store = voices.Store()
    assert "山田" in store.profiles  # 12 秒話した
    assert "佐藤" not in store.profiles  # 1 秒ほどの相づちだけ
    assert any("佐藤" in m and "保存しません" in m for m in logged)


def test_同じ会議を処理し直しても声の会議の数は増えない(tmp_path, monkeypatch):
    from datetime import datetime

    from meeting import meeting

    monkeypatch.setattr(voices, "voices_dir", lambda: tmp_path)
    started = datetime(2026, 1, 15, 10, 0).astimezone()
    us = [Utterance(0, 12, "A", "長めの発言")]
    for _ in range(2):  # 2 回目は「…_2」のフォルダになる
        d = meeting.create_meeting_dir(tmp_path / "out", "定例", started)
        meeting.write_manifest(d, "定例", started, [])
        naming.remember_voices(d, {"A": "山田"}, {"A": np.array([1.0, 0.0])}, us)
    assert d.name.endswith("_2")
    assert voices.Store().profiles["山田"].meetings == 1

    # 別の会議なら数える
    other = meeting.create_meeting_dir(tmp_path / "out", "定例2", started)
    meeting.write_manifest(other, "定例2", started, [])
    naming.remember_voices(other, {"A": "山田"}, {"A": np.array([1.0, 0.0])}, us)
    assert voices.Store().profiles["山田"].meetings == 2


def test_違うモデルの特徴は読まない(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"model": "old", "profiles": [{"name": "x"}]}), encoding="utf-8")
    assert voices.Store(path).profiles == {}


def test_長い発言から特徴を取る():
    us = [
        Utterance(0, 0.5, "A", "短い"),
        Utterance(1, 4, "A", "長い"),
        Utterance(5, 7, "A", "中くらい"),
        Utterance(8, 20, "B", "別の人"),
    ]
    assert voices.clips_for(us, "A") == [(1, 4), (5, 7)]

    class Fake:
        def embed(self, samples):
            return np.array([float(samples.size), 1.0])

    samples = np.zeros(16000 * 10, dtype=np.float32)
    emb = voices.speaker_embedding(Fake(), samples, [(1, 4)], offset=0.5)
    assert emb is not None and emb[0] > 0.99  # 3 秒分 = 48000 サンプルを渡している


# --- Gemini ---

GEMINI = """﻿文字起こし
00:00:00

山田 太郎: おはようございます。今日は来期の予算について話します。
佐藤 花子: よろしくお願いします。資料は共有済みです。
00:01:05

山田 太郎: まず全体の数字から見ていきましょう。売上は前年比で一割増です。
佐藤 花子: 人件費のところは確認が必要ですね。
山田 太郎: そうですね、次回までに確認します。
"""


def test_Gemini_の文字起こしを読む():
    lines = gemini.parse(GEMINI)
    assert lines[0] == gemini.Line(
        0, "山田 太郎", "おはようございます。今日は来期の予算について話します。"
    )
    assert lines[2].time_sec == 65
    assert gemini.looks_like_transcript(lines)
    assert not gemini.looks_like_transcript(gemini.parse("メモ: 一行だけ"))


def test_Gemini_と文字の並びで突き合わせる():
    ours = [
        Utterance(0, 3, "話者A", "おはようございます今日は来季の予算について話します"),
        Utterance(3, 5, "話者B", "よろしくお願いします資料は共有済みです"),
        Utterance(60, 66, "話者A", "まず全体の数字から見ていきましょう売上は前年比で1割増です"),
        Utterance(66, 70, "話者B", "人件費のところは確認が必要ですね"),
    ]
    best = gemini.best_names(gemini.vote(ours, gemini.parse(GEMINI)))
    assert best["話者A"][0] == "山田 太郎" and best["話者A"][2]
    assert best["話者B"][0] == "佐藤 花子"


# 声で分けた話者 A に、佐藤さんの発言が 1 つ混ざっている
MIXED = [
    Utterance(0, 3, "話者A", "おはようございます今日は来季の予算について話します"),
    Utterance(3, 5, "話者A", "よろしくお願いします資料は共有済みです"),
    Utterance(60, 66, "話者A", "まず全体の数字から見ていきましょう売上は前年比で1割増です"),
    Utterance(66, 70, "話者B", "人件費のところは確認が必要ですね"),
    Utterance(70, 71, "話者B", "はい"),
    Utterance(71, 72, "話者C", "えーと"),
    Utterance(72, 75, SELF_SPEAKER, "そうですね次回までに確認します"),
    Utterance(75, 76, "話者A", "なるほど"),
]


def test_発言ごとに_Gemini_の名前を決める():
    names = gemini.utterance_names(MIXED, gemini.parse(GEMINI))
    assert names == {0: "山田 太郎", 1: "佐藤 花子", 2: "山田 太郎", 3: "佐藤 花子", 6: "山田 太郎"}


def test_Gemini_で分かった発言を名前ごとの話者にまとめ直す():
    regrouped, names, sources = naming.regroup(MIXED, gemini.parse(GEMINI))

    # 混ざっていた発言は佐藤さんへ。A は Gemini で山田さんと確かなので、分からない発言も山田さんへ。
    # B は一致した文字が少なく確かでないので、分からない発言は声で分けた話者のまま。本人はそのまま
    assert [u.speaker for u in regrouped] == [
        "話者A",
        "話者B",
        "話者A",
        "話者B",
        "話者C",
        "話者D",
        SELF_SPEAKER,
        "話者A",
    ]
    assert names == {"話者A": "山田 太郎", "話者B": "佐藤 花子"}
    assert sources == {"話者A": "Gemini", "話者B": "Gemini"}
    assert [u.text for u in regrouped] == [u.text for u in MIXED]


def test_画面の名前も発言ごとに使い_Gemini_を先に信頼する():
    turns = [
        # 画面では、最初の 2 つの発言の間ずっと佐藤さん（Gemini と食い違うので Gemini を取る）
        screen.Turn(0.5, 5.5, "佐藤 花子"),
        # 「はい」と「えーと」は Gemini では分からないが、画面で分かる
        screen.Turn(70.5, 71.5, "鈴木 一郎"),
        screen.Turn(71.5, 72.5, "あなた"),
    ]
    regrouped, names, sources = naming.regroup(MIXED, gemini.parse(GEMINI), turns, lag=0.5)
    by_text = {u.text: u.speaker for u in regrouped}
    named = {u.text: names.get(u.speaker, u.speaker) for u in regrouped}
    assert named["おはようございます今日は来季の予算について話します"] == "山田 太郎"
    assert named["はい"] == "鈴木 一郎"
    # 自分の枠が光っていた発言は本人
    assert by_text["えーと"] == SELF_SPEAKER
    assert sources[by_text["はい"]] == "画面"


# --- 候補のまとめ ---


def test_声_Gemini_の順に信頼する():
    result = naming.suggest(
        ["A", "B", "C", "D"],
        voice={"A": ("山田", 0.8, True), "B": ("田中", 0.4, False)},
        gemini_best={"B": ("佐藤", 0.9, True), "D": ("高橋", 0.3, False)},
        known_names=["山田", "伊藤"],
    )
    assert (result["A"].name, result["A"].confident, result["A"].source) == ("山田", True, "声")
    assert (result["B"].name, result["B"].confident, result["B"].source) == ("佐藤", True, "Gemini")
    assert (result["C"].name, result["C"].confident) == ("", False)
    assert (result["D"].name, result["D"].confident) == ("高橋", False)
    assert result["B"].candidates == ["田中", "佐藤", "山田", "伊藤"]


def test_Gemini_でまとめた話者を先に信頼する():
    result = naming.suggest(
        ["A", "B"],
        voice={"A": ("佐藤", 0.9, True), "B": ("山田", 0.9, True)},
        gemini_best={},
        known_names=[],
        grouped={"A": "山田"},
    )
    assert (result["A"].name, result["A"].confident, result["A"].source) == ("山田", True, "Gemini")
    assert result["A"].candidates == ["山田", "佐藤"]
    # 同じ名前が声でも付いたら、声の方だけ確認に回す
    assert not result["B"].confident


def test_同じ名前が2人に付いたら確認に回す():
    result = naming.suggest(
        ["A", "B"],
        voice={"A": ("山田", 0.8, True)},
        gemini_best={"B": ("山田", 0.9, True)},
        known_names=[],
    )
    assert not result["A"].confident and not result["B"].confident


def _meeting_dir(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "meeting.json").write_text(
        json.dumps({"title": "定例", "started_at": "2026-10-15T16:00:00+09:00"}), encoding="utf-8"
    )
    utterances = [
        {"start": 0.0, "end": 2.0, "speaker": "話者A", "text": "はい", "words": []},
        {"start": 3.0, "end": 4.0, "speaker": "話者B", "text": "どうも", "words": []},
        {"start": 4.5, "end": 5.0, "speaker": "話者C", "text": "そうです", "words": []},
        {"start": 6.0, "end": 7.0, "speaker": SELF_SPEAKER, "text": "了解", "words": []},
    ]
    data = {"schema": 1, "sources": {}, "utterances": utterances}
    (d / TRANSCRIPT_JSON).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return d


def test_名前を付けて発言録を書き直す(tmp_path):
    d = _meeting_dir(tmp_path)
    naming.apply(d, {"話者A": "山田", "話者B": "佐藤", "話者C": "佐藤 ", "本人": ""})

    md = (d / TRANSCRIPT_MD).read_text(encoding="utf-8")
    assert "[00:00:00] **山田**: はい" in md
    # 同じ人が 2 つに分かれていたら、同じ名前でまとまる
    assert "[00:00:03] **佐藤**: どうもそうです" in md
    assert "**本人**: 了解" in md
    assert json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))["names"]["話者C"] == "佐藤"


# --- Claude の候補 ---


# --- 確認画面 ---


def test_確認画面で名前を保存する():
    suggestions = {
        "話者A": naming.Suggestion("話者A", "山田", True, "声", "似ている", ["山田"]),
        "話者B": naming.Suggestion("話者B", "", False, "", "", ["佐藤"]),
    }
    us = [Utterance(0, 2, "話者A", "<b>はい</b>"), Utterance(3, 4, "話者B", "どうも")]
    samples = np.zeros(16000 * 5, dtype=np.float32)
    r = review.Review("定例", suggestions, us, samples, offset=0.0)
    out = {}
    t = threading.Thread(target=lambda: out.update(r.run(open_browser=False, log=lambda m: None)))
    t.start()

    with urllib.request.urlopen(r.url) as res:
        html = res.read().decode("utf-8")
    assert "&lt;b&gt;はい&lt;/b&gt;" in html  # 発言は HTML として解釈しない
    assert 'value="山田"' in html and "確認なしで付けます" in html
    with urllib.request.urlopen(r.url + "clip/0/0") as res:
        assert res.headers["Content-Type"] == "audio/wav"
        assert res.read()[:4] == b"RIFF"
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(r.url.replace(r.token, "wrong"))
    req = urllib.request.Request(
        r.url + "save",
        data=json.dumps({"話者A": "山田", "話者B": "佐藤", "話者Z": "x"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as res:
        assert res.status == 200
    t.join(timeout=5)

    assert out == {"話者A": "山田", "話者B": "佐藤"}


# --- まとめて動かす ---


def test_声とGeminiで確認なしに名前を付ける(tmp_path, monkeypatch):
    d = _meeting_dir(tmp_path)
    store = voices.Store()
    store.add("山田", np.array([1.0, 0.0, 0.0]), "前の会議")
    store.save()
    vectors = {"話者A": [1.0, 0.0, 0.0], "話者B": [0.0, 1.0, 0.0], "話者C": [0.0, 0.0, 1.0]}

    monkeypatch.setattr("meeting.audio.load", lambda path: np.zeros(16000 * 10, "float32"))
    monkeypatch.setattr(voices, "Extractor", lambda threads: None)
    monkeypatch.setattr(voices, "clips_for", lambda us, sp: sp)
    monkeypatch.setattr(voices, "speech_seconds", lambda us, sp: 60.0)
    monkeypatch.setattr(
        voices, "speaker_embedding", lambda ex, samples, sp, offset: np.array(vectors[sp])
    )
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    data["sources"] = {"main": {"path": "x.m4a", "offset_sec": 0.0}}
    (d / TRANSCRIPT_JSON).write_text(json.dumps(data), encoding="utf-8")
    gem = {"話者B": ("佐藤", 1.0, True), "話者C": ("鈴木", 1.0, True)}
    monkeypatch.setattr(gemini, "best_names", lambda votes: gem)
    monkeypatch.setattr(gemini, "utterance_names", lambda us, lines: {})

    names = naming.run(d, 1, gemini_text=GEMINI, log=lambda m: None)

    assert names == {"話者A": "山田", "話者B": "佐藤", "話者C": "鈴木"}
    saved = voices.Store()
    assert saved.profiles["山田"].meetings == 2
    assert saved.profiles["佐藤"].meetings == 1

    # 同じ会議でもう一度付けても、会議の数は増えない
    naming.run(d, 1, gemini_text=GEMINI, log=lambda m: None)
    again = voices.Store()
    assert again.profiles["山田"].meetings == 2
    assert again.profiles["佐藤"].meetings == 1


def test_会議フォルダに残した_Gemini_の文字起こしで名前を付ける(tmp_path):
    d = _meeting_dir(tmp_path)
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    data["utterances"] = [
        {"start": u.start, "end": u.end, "speaker": u.speaker, "text": u.text, "words": []}
        for u in MIXED
    ]
    (d / TRANSCRIPT_JSON).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    gemini.save(d, GEMINI, MIXED)

    names = naming.run(d, 1, log=lambda m: None)

    assert names == {"話者A": "山田 太郎", "話者B": "佐藤 花子"}
    saved = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert [u["speaker"] for u in saved["utterances"]][:4] == ["話者A", "話者B", "話者A", "話者B"]
    md = (d / TRANSCRIPT_MD).read_text(encoding="utf-8")
    assert "**佐藤 花子**: よろしくお願いします資料は共有済みです" in md
    assert "**話者C**: はい" in md


def test_voices_で一覧して消す(capsys):
    store = voices.Store()
    store.add("山田", np.array([1.0, 0.0]), "会議1")
    store.save()

    assert cli.main(["voices"]) == 0
    assert "山田（会議 1 回分" in capsys.readouterr().out
    assert cli.main(["voices", "--delete", "山田"]) == 0
    assert voices.Store().profiles == {}
    assert cli.main(["voices", "--delete", "山田"]) == 1


def test_names_は発言録が無ければエラー(tmp_path, capsys):
    assert cli.main(["names", str(tmp_path)]) == 1
    assert "発言録がまだありません" in capsys.readouterr().err


# --- 名前の付いていない話者（スキルから付ける） ---


def _unnamed_dir(tmp_path):
    d = _meeting_dir(tmp_path)
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    data["utterances"] = [
        {"start": 0.0, "end": 2.0, "speaker": "話者A", "text": "鈴木さん、どうですか", "words": []},
        {"start": 3.0, "end": 9.0, "speaker": "話者B", "text": "はい、進んでいます", "words": []},
        {"start": 10.0, "end": 12.0, "speaker": "話者C", "text": "了解です", "words": []},
    ]
    data["names"] = {"話者A": "山田"}
    data["name_suggestions"] = {
        "話者B": {
            "name": "鈴木",
            "source": "Gemini",
            "detail": "42% 一致（低め）",
            "candidates": ["鈴木", "佐藤"],
        }
    }
    (d / TRANSCRIPT_JSON).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return d


def test_名前の付いていない話者を候補と前後の発言つきで一覧する(tmp_path):
    d = _unnamed_dir(tmp_path)

    text = speaker_names.describe(d)

    assert "名前の付いていない話者が 2 人います" in text
    assert "## 話者B（発言 1 件、計 0 分 6 秒）" in text
    assert "候補: 鈴木（Gemini: 42% 一致（低め））" in text
    assert "ほかに出てきた名前: 佐藤" in text
    # 呼びかけが分かるように、直前の発言も出す
    assert "  [00:00:00] 山田: 鈴木さん、どうですか\n→ [00:00:03] 話者B: はい、進んでいます" in text
    assert f'meeting names "{d}" --set "話者B=名前"' in text


def test_スキルで決めた名前を付ける_付け直す_外す(tmp_path, capsys):
    d = _unnamed_dir(tmp_path)

    assert cli.main(["names", str(d), "--set", "話者B=鈴木", "--set", "話者C=佐藤"]) == 0
    out = capsys.readouterr().out
    assert "名前の付いていない話者はいません。" in out
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert data["names"] == {"話者A": "山田", "話者B": "鈴木", "話者C": "佐藤"}
    assert data["name_suggestions"] == {}
    assert "**鈴木**: はい、進んでいます" in (d / TRANSCRIPT_MD).read_text(encoding="utf-8")

    # いま付いている名前でも指せる。右を空にすると外す
    assert cli.main(["names", str(d), "--set", "佐藤=佐藤 花子", "--set", "山田="]) == 0
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert data["names"] == {"話者B": "鈴木", "話者C": "佐藤 花子"}
    assert "名前の付いていない話者が 1 人います" in capsys.readouterr().out


def test_いない話者には名前を付けない(tmp_path, capsys):
    d = _unnamed_dir(tmp_path)
    assert cli.main(["names", str(d), "--set", "話者Z=鈴木"]) == 1
    assert "その話者は発言録にいません: 話者Z" in capsys.readouterr().err
    assert cli.main(["names", str(d), "--set", "鈴木"]) == 1
    assert "「話者C=山田」の形" in capsys.readouterr().err


def test_names_の_list_は一覧だけ出す(tmp_path, capsys):
    d = _unnamed_dir(tmp_path)
    assert cli.main(["names", str(d), "--list"]) == 0
    assert "## 話者C" in capsys.readouterr().out


def test_確かでない話者の候補を残す(tmp_path):
    d = _meeting_dir(tmp_path)

    names = naming.run(d, 1, log=lambda m: None)

    assert names == {}
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert set(data["name_suggestions"]) == {"話者A", "話者B", "話者C"}
    assert data["name_suggestions"]["話者A"]["name"] == ""


def _mixed_dir(tmp_path):
    d = _meeting_dir(tmp_path)
    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    data["utterances"] = [
        {"start": 0.0, "end": 2.0, "speaker": "話者A", "text": "始めます", "words": []},
        {"start": 3.0, "end": 5.0, "speaker": "話者B", "text": "よろしく", "words": []},
        {"start": 5.5, "end": 7.0, "speaker": "話者B", "text": "お願いします", "words": []},
        {"start": 10.0, "end": 12.0, "speaker": "話者A", "text": "では", "words": []},
        {"start": 65.0, "end": 70.0, "speaker": "話者B", "text": "資料を共有します", "words": []},
        {"start": 80.0, "end": 85.0, "speaker": "話者B", "text": "以上です", "words": []},
    ]
    data["names"] = {"話者A": "山田"}
    data["name_suggestions"] = {"話者B": {"name": "", "candidates": []}}
    (d / TRANSCRIPT_JSON).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return d


def test_時刻で発言1つだけに名前を付ける(tmp_path, capsys):
    d = _mixed_dir(tmp_path)

    # 00:00:03 は 2 つの発言がまとまった 1 つの発言。すでにいる山田に入れる。1:05 は新しい人
    args = ["names", str(d), "--set", "00:00:03=山田", "--set", "1:05=鈴木"]
    assert cli.main(args) == 0

    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    speakers = [u["speaker"] for u in data["utterances"]]
    assert speakers[:5] == ["話者A", "話者A", "話者A", "話者A", "話者C"]
    assert data["names"] == {"話者A": "山田", "話者C": "鈴木"}
    # 残った 1 つはまだ名前が無い
    assert speakers[5] == "話者B"
    assert "話者B" in data["name_suggestions"]
    md = (d / TRANSCRIPT_MD).read_text(encoding="utf-8")
    assert "**鈴木**: 資料を共有します" in md


def test_時刻で付けた残りが無くなった話者は消える_空なら話者不明(tmp_path):
    d = _mixed_dir(tmp_path)

    speaker_names.assign(
        d,
        {"00:00:03": "山田", "00:01:05": "鈴木", "00:01:20": ""},
        log=lambda m: None,
    )

    data = json.loads((d / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert data["utterances"][5]["speaker"] == "話者不明"
    assert data["name_suggestions"] == {}
    assert speaker_names.describe(d) == "名前の付いていない話者はいません。"


def test_その時刻の発言が無ければエラー(tmp_path, capsys):
    d = _mixed_dir(tmp_path)
    assert cli.main(["names", str(d), "--set", "00:00:08=山田"]) == 1
    assert "その時刻の発言は発言録にありません: 00:00:08" in capsys.readouterr().err


def test_一覧に時刻で付ける書き方も出す(tmp_path):
    text = speaker_names.describe(_mixed_dir(tmp_path))
    assert '--set "00:00:03=名前"' in text
