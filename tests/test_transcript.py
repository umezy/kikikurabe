import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from meeting import asr, audio, cli, diarize, transcript  # noqa: E402
from meeting.meeting import InputFile  # noqa: E402

JST = timezone(timedelta(hours=9))
W = asr.Word


def test_時刻に話している人():
    turns = [diarize.Turn(0, 2, "s1"), diarize.Turn(3, 5, "s2")]
    assert transcript.speaker_at(turns, 1.0) == "s1"
    assert transcript.speaker_at(turns, 2.4) == "s1"  # 誰も話していなければ近いほう
    assert transcript.speaker_at(turns, 2.8) == "s2"
    assert transcript.speaker_at([], 1.0) is None


def test_話者の切り替わりで区切りを分ける():
    seg = asr.Segment(
        0.0, 4.0, "はいそうです", (W(0.0, 0.5, "は"), W(0.5, 1.0, "い"), W(2.0, 3.0, "そうです"))
    )
    turns = [diarize.Turn(0, 1.5, "s1"), diarize.Turn(1.5, 4, "s2")]

    result = transcript.split_by_speaker([seg], turns)

    assert [(u.speaker, u.text, u.start, u.end) for u in result] == [
        ("s1", "はい", 0.0, 1.0),
        ("s2", "そうです", 2.0, 3.0),
    ]


def test_単語の時刻が無ければ区切りごとに付ける():
    segs = [asr.Segment(0, 2, "あ"), asr.Segment(10, 11, "い")]
    turns = [diarize.Turn(0, 3, "s1")]
    result = transcript.split_by_speaker(segs, turns)
    assert [u.speaker for u in result] == ["s1", transcript.UNKNOWN_SPEAKER]


def test_話した順に話者A_Bと呼ぶ():
    us = [
        transcript.Utterance(5, 6, "s9", "c"),
        transcript.Utterance(0, 1, "s3", "a"),
        transcript.Utterance(2, 3, transcript.SELF_SPEAKER, "b"),
        transcript.Utterance(7, 8, "s3", "d"),
    ]
    result = transcript.letter_names(us)
    assert [(u.speaker, u.text) for u in result] == [
        ("話者A", "a"),
        ("本人", "b"),
        ("話者B", "c"),
        ("話者A", "d"),
    ]


def test_27人目からは2文字():
    assert transcript.letter(0) == "A"
    assert transcript.letter(25) == "Z"
    assert transcript.letter(26) == "AA"
    assert transcript.letter(27) == "AB"


def test_同じ話者の続きはまとめる():
    us = [
        transcript.Utterance(0, 1, "A", "は", (W(0, 1, "は"),)),
        transcript.Utterance(1.5, 2, "A", "い", (W(1.5, 2, "い"),)),
        transcript.Utterance(10, 11, "A", "次"),
        transcript.Utterance(11, 12, "B", "どうぞ"),
    ]
    result = transcript.merge(us)
    assert [(u.speaker, u.text, u.start, u.end) for u in result] == [
        ("A", "はい", 0, 2),
        ("A", "次", 10, 11),
        ("B", "どうぞ", 11, 12),
    ]
    assert len(result[0].words) == 2


def test_発言録の書式():
    text = transcript.render(
        "定例",
        datetime(2026, 10, 15, 16, 0, tzinfo=JST),
        [transcript.Utterance(3725, 3730, "話者A", "はい")],
    )
    assert text.startswith("# 発言録: 定例\n")
    assert "- 日時: 2026-10-15 16:00 から" in text
    assert "- 話者: 話者A" in text
    assert "[01:02:05] **話者A**: はい" in text


class FakeEngine:
    name = "fake"
    description = "fake"

    def __init__(self, events):
        self.events = events

    def load(self):
        pass

    def unload(self):
        self.events.append("文字起こしを手放す")

    def transcribe(self, samples, progress=lambda s: None):
        self.events.append("文字起こし")
        progress(1.0)
        # 音声の長さで、相手の録音と本人のマイクを見分ける
        if samples.size > audio.SAMPLE_RATE * 5:
            return [
                asr.Segment(0, 2, "こんにちは", (W(0, 2, "こんにちは"),)),
                asr.Segment(3, 4, "どうも", (W(3, 4, "どうも"),)),
            ]
        return [asr.Segment(1, 2, "よろしく", (W(1, 2, "よろしく"),))]


class FakeDiarizer:
    name = "fakedz"
    description = "fakedz"

    def __init__(self):
        self.events = []

    def load(self):
        pass

    def unload(self):
        pass

    def diarize(self, samples, num_speakers=None):
        self.events.append("話者分け")
        self.num_speakers = num_speakers
        return [diarize.Turn(0, 2.5, "話者1"), diarize.Turn(2.5, 5, "話者2")]


@pytest.fixture
def fakes(monkeypatch):
    dz = FakeDiarizer()
    monkeypatch.setattr(
        asr, "engines", lambda threads, hotwords=(): {"fake": FakeEngine(dz.events)}
    )
    monkeypatch.setattr(diarize, "diarizers", lambda threads: {"fakedz": dz})
    monkeypatch.setattr(
        audio,
        "load",
        lambda path, start=0.0, duration=None: np.zeros(
            audio.SAMPLE_RATE * (3 if "mic" in path.name else 10), dtype=np.float32
        ),
    )
    return dz


def _input(path, start):
    return InputFile(
        path=Path(path), kind="audio", size_bytes=1, modified_at=start, created_at=start
    )


def test_本人のマイクと相手の録音を合わせる(tmp_path, fakes):
    t0 = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    main = _input("others.m4a", t0)
    mic = _input("mic.m4a", t0 + timedelta(seconds=10))

    result = transcript.run(
        tmp_path, "定例", t0, main, mic, "fake", "fakedz", 2, num_speakers=3, log=lambda m: None
    )

    assert [(u.start, u.speaker, u.text) for u in result] == [
        (0, "話者A", "こんにちは"),
        (3, "話者B", "どうも"),
        (11, "本人", "よろしく"),  # マイクは 10 秒遅れて始まった
    ]
    assert fakes.num_speakers == 2  # 本人の分を引いた人数で分ける
    # 文字起こしのモデルを手放してから話者を分ける
    assert fakes.events == ["文字起こし", "文字起こし", "文字起こしを手放す", "話者分け"]
    md = (tmp_path / "transcript.md").read_text(encoding="utf-8")
    assert "[00:00:11] **本人**: よろしく" in md
    data = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert data["transcription"] == "fake"
    assert data["sources"]["mic"] == {"path": str(Path("mic.m4a")), "offset_sec": 10.0}
    assert data["utterances"][0]["words"][0]["text"] == "こんにちは"
    assert "cross_check" not in data


class OtherEngine:
    description = "other"

    def __init__(self, name, events, fail=False):
        self.name = name
        self.events = events
        self.fail = fail

    def load(self):
        if self.fail:
            raise OSError("取得できません")

    def unload(self):
        self.events.append(f"{self.name} を手放す")

    def transcribe(self, samples, progress=lambda s: None):
        self.events.append(self.name)
        return [asr.Segment(0.5, 3.5, "こんにちはどうも")]


def test_突き合わせ用にほかのモデルでも文字にする(tmp_path, fakes, monkeypatch):
    events = fakes.events
    engines = {
        "fake": FakeEngine(events),
        "other": OtherEngine("other", events),
        "broken": OtherEngine("broken", events, fail=True),
    }
    monkeypatch.setattr(asr, "engines", lambda threads, hotwords=(): engines)
    t0 = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    logs = []

    transcript.run(
        tmp_path,
        "定例",
        t0,
        _input("others.m4a", t0 + timedelta(seconds=5)),
        None,
        "fake",
        "fakedz",
        2,
        cross_check=["broken", "other"],
        log=logs.append,
    )

    data = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    # 発言録と同じく、会議の時刻にそろえて残す
    assert data["cross_check"] == [
        {"engine": "other", "segments": [{"start": 5.5, "end": 8.5, "text": "こんにちはどうも"}]}
    ]
    assert any("broken は動かなかったので、突き合わせに使いません" in m for m in logs)
    # 1 つずつ手放してから次を読み込み、最後に話者を分ける
    assert events == [
        "文字起こし",
        "文字起こしを手放す",
        "broken を手放す",
        "other",
        "other を手放す",
        "話者分け",
    ]


def test_process_で発言録まで作る(tmp_path, fakes, monkeypatch, capsys):
    engines = {"fake": FakeEngine(fakes.events), "other": OtherEngine("other", fakes.events)}
    monkeypatch.setattr(asr, "engines", lambda threads, hotwords=(): engines)
    monkeypatch.setattr(asr, "DEFAULT_ENGINE", "fake")
    # 発言録の元にするモデルは、突き合わせには使わない
    monkeypatch.setattr(asr, "DEFAULT_CROSS_CHECK", ("fake", "other"))
    monkeypatch.setattr(diarize, "DEFAULT_DIARIZER", "fakedz")
    rec = tmp_path / "rec.m4a"
    rec.write_bytes(b"x")

    assert cli.main(["process", str(rec), "--output", str(tmp_path / "out"), "--no-names"]) == 0

    (folder,) = (tmp_path / "out").iterdir()
    assert (folder / "transcript.md").exists()
    assert "発言録を作りました" in capsys.readouterr().out
    data = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
    assert [c["engine"] for c in data["cross_check"]] == ["other"]


def test_process_の知らないモデルは設定のエラー(tmp_path, fakes, capsys):
    path = tmp_path / "config" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[models]\ntranscription = "nope"\n', encoding="utf-8")
    rec = tmp_path / "rec.m4a"
    rec.write_bytes(b"x")

    assert cli.main(["process", str(rec), "--output", str(tmp_path / "out")]) == 1
    assert "models.transcription に知らないモデルがあります: nope" in capsys.readouterr().err

    path.write_text('[models]\ntranscription = "fake"\ncross_check = ["nope"]\n', encoding="utf-8")
    assert cli.main(["process", str(rec), "--output", str(tmp_path / "out")]) == 1
    assert "models.cross_check） に知らないモデルがあります: nope" in capsys.readouterr().err


def test_process_はマイクだけではエラー(tmp_path, capsys):
    mic = tmp_path / "mic.m4a"
    mic.write_bytes(b"x")
    memo = tmp_path / "memo.txt"
    memo.write_text("x", encoding="utf-8")
    assert cli.main(["process", str(memo), "--mic", str(mic), "--no-transcribe"]) == 1
    assert "相手の声の録音" in capsys.readouterr().err
