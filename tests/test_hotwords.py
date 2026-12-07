import json
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("numpy")

from meeting import asr, dictionary, hotwords, transcript  # noqa: E402

GEMINI = "\n".join(
    ["00:00:00"]
    + ["山田太郎（やまピー / Yamapy）: 今日はよろしくお願いします"] * 3
    + ["K 21 (K21/佐藤花子/Sato Hanako): はい、お願いします"] * 2
    + ["すずぴ: 資料を共有します"] * 4
)


def test_表示名を呼ばれそうな語に分ける():
    assert hotwords.name_parts("山田太郎（やまピー / Yamapy）") == [
        "山田太郎",
        "やまピー",
        "Yamapy",
    ]
    assert hotwords.name_parts("K 21 (K21/佐藤花子/Sato Hanako)") == [
        "K21",
        "佐藤花子",
        "Sato",
        "Hanako",
    ]


def test_話した人の日本語の名前_辞書_ローマ字の順に上限まで選ぶ(monkeypatch):
    entries = [dictionary.Entry("ExampleApp"), dictionary.Entry("やまピー")]

    words = hotwords.collect(GEMINI, entries)

    # 話した量の多い人から。重複は 1 回だけ
    assert words[:5] == ["すずぴ", "山田太郎", "やまピー", "佐藤花子", "ExampleApp"]
    assert words[5:] == ["Yamapy", "K21", "Sato", "Hanako"]

    monkeypatch.setattr(hotwords, "MAX_CHARS", 12)
    assert hotwords.collect(GEMINI, entries) == ["すずぴ", "山田太郎", "やまピー"]


def test_Gemini_が無ければ辞書だけ():
    assert hotwords.collect(None, [dictionary.Entry("Example, Cloud")]) == ["Example  Cloud"]
    assert hotwords.collect("ただのメモ", []) == []


def test_Whisper_系には語を渡す():
    engines = asr.engines(1, ["やまピー", "すずぴ"])
    assert engines["whisper-turbo"].options["hotwords"] == "やまピー すずぴ"
    assert engines["kotoba-v2"].options["hotwords"] == "やまピー すずぴ"
    assert "hotwords" not in asr.engines(1)["whisper-turbo"].options


class _Engine:
    name = "fake"
    description = "fake"

    def load(self):
        pass

    def unload(self):
        pass

    def transcribe(self, samples, progress=lambda s: None):
        return [asr.Segment(0.5, 1.5, "こんにちは")]


def test_突き合わせのモデルに語を渡し_発言録に残す(tmp_path, monkeypatch):
    import numpy as np

    from meeting import audio, diarize
    from meeting.meeting import InputFile

    given = []

    def fake_engines(threads, words=()):
        given.append(list(words))
        return {"fake": _Engine(), "other": _Engine()}

    class _Dz:
        description = "dz"

        def load(self):
            pass

        def unload(self):
            pass

        def diarize(self, samples, n):
            return [diarize.Turn(0.0, 2.0, "S1")]

    monkeypatch.setattr(asr, "engines", fake_engines)
    monkeypatch.setattr(diarize, "diarizers", lambda threads: {"dz": _Dz()})
    monkeypatch.setattr(audio, "load", lambda path, *a: np.zeros(16000 * 2, "float32"))
    t0 = datetime(2026, 10, 15, 16, 0, tzinfo=timezone(timedelta(hours=9)))
    main = InputFile(tmp_path / "a.m4a", "audio", 3, t0, 2.0, t0)

    transcript.run(
        tmp_path,
        "定例",
        t0,
        main,
        None,
        "fake",
        "dz",
        1,
        cross_check=["other"],
        hotwords=["やまピー"],
        log=lambda m: None,
    )

    assert given == [["やまピー"], ["やまピー"]]
    data = json.loads((tmp_path / transcript.TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    assert data["hotwords"] == ["やまピー"]
