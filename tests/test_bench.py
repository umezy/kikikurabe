import json
import shutil
import subprocess
import sys
import types

import pytest

np = pytest.importorskip("numpy")

from meeting import asr, audio, bench, cli, diarize, models  # noqa: E402
from meeting.text import normalize  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg が無い")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("こんにちは、世界。", "こんにちは世界"),
        ("Ｈ２Ａは １００ 億円！", "H2Aは100億円"),
        ("「はい」（笑）…", "はい笑"),
        # 漢数字と算用数字の違いで誤りに数えない。万・億は算用数字でも残すので、そのまま
        ("十八歳で百億円", "18歳で100億円"),
        ("二千二十六年、二〇二六年", "2026年2026年"),
        ("千九百八十四", "1984"),
        ("三万人", "3万人"),
    ],
)
def test_誤り率のために表記をそろえる(text, expected):
    assert normalize(text) == expected


def test_文字の誤り率():
    assert bench.cer("こんにちは", "こんにちは。") == 0.0
    assert bench.cer("こんばんは", "こんにちは") == pytest.approx(2 / 5)
    assert bench.cer("", "あい") == 1.0
    assert bench.cer("", "") == 0.0


def test_kotoba_は単語の時刻を求めない():
    calls = []

    class Model:
        def transcribe(self, samples, **options):
            calls.append(options)
            return iter(()), None

    found = asr.engines(1)
    for name in ("whisper-turbo", "kotoba-v2"):
        found[name]._model = Model()
        found[name].transcribe(np.zeros(16000, dtype=np.float32))
    assert [c["word_timestamps"] for c in calls] == [True, False]


def test_Whisper_は固定した版のファイルから読む(monkeypatch, tmp_path):
    loaded = []

    def whisper_model(path, **options):
        loaded.append((path, options))

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=whisper_model)
    )
    monkeypatch.setattr(models, "ensure_hf", lambda name: tmp_path / name)

    for name in ("whisper-turbo", "kotoba-v2"):
        engine = asr.engines(2)[name]
        assert engine.model in models.HF_MODELS
        engine.load()

    # Hugging Face のキャッシュ（リンクを使う）には取りに行かない
    assert [path for path, _ in loaded] == [
        str(tmp_path / "whisper-large-v3-turbo"),
        str(tmp_path / "kotoba-whisper-v2.0"),
    ]
    assert all("download_root" not in options for _, options in loaded)


def test_録音に無い文は捨てる():
    W = asr.Word
    segments = [
        asr.Segment(0.0, 2.0, "はい", (W(0.0, 1.0, "は"), W(1.0, 2.0, "い"))),
        # 終わりで録音より後にはみ出す区切りは、録音の終わりまでにする
        asr.Segment(
            8.0, 11.0, "どうも", (W(8.0, 9.5, "ど"), W(9.5, 10.0, "う"), W(10.5, 11.0, "も"))
        ),
        # 録音の終わりに詰め込まれた、長さの割に文字の多すぎる区切り
        asr.Segment(9.1, 9.6, "ご視聴ありがとうございました。また次回お会いしましょう"),
        # 録音より後に始まる区切り
        asr.Segment(10.0, 12.0, "作られた文"),
    ]
    result = asr.plausible(segments, 10.0)
    assert [(s.start, s.end, s.text) for s in result] == [(0.0, 2.0, "はい"), (8.0, 10.0, "どうも")]
    assert [w.text for w in result[1].words] == ["ど", "う"]
    assert result[1].words[-1].end == 10.0


def test_Qwen3_の言語の印を文字から除く(monkeypatch):
    texts = iter(["language Japanese<asr_text>来期の予算です", "language None<asr_text>"])

    class Stream:
        def accept_waveform(self, rate, samples):
            pass

    class Recognizer:
        def create_stream(self):
            return Stream()

        def decode_stream(self, stream):
            stream.result = types.SimpleNamespace(text=next(texts), tokens=[], timestamps=[])

    samples = np.zeros(48000, dtype=np.float32)
    monkeypatch.setattr(asr, "speech_pieces", lambda *a: [(0.0, samples[:16000]), (2.0, samples)])
    engine = asr.SherpaOffline("qwen3-asr-1.7b", "", 1, lambda threads: Recognizer())
    engine._recognizer = Recognizer()

    segments = engine.transcribe(samples)

    assert [(s.start, s.text) for s in segments] == [(0.0, "来期の予算です")]


def test_Ruby_ASR_の読みを除き_区切りの順に並べる(monkeypatch):
    samples = np.zeros(16000 * 30, dtype=np.float32)
    pieces = [(0.0, samples[: 16000 * 9]), (10.0, samples[: 16000 * 2]), (13.0, samples[:16000])]
    monkeypatch.setattr(asr, "speech_pieces", lambda *a: pieces)
    answers = {
        16000 * 9: "七[なな]年間[ねんかん]でロスにも",
        16000 * 2: "language Japanese<asr_text>友達[ともだち]できた",
        16000: "",
    }
    batches = []

    class Model:
        def transcribe(self, audio, language):
            batches.append([a.size for a, _ in audio])
            assert language == "Japanese"
            return [types.SimpleNamespace(text=answers[a.size]) for a, _ in audio]

    engine = asr.QwenAsrTorch("ruby", "ruby-asr-1.7b", "subtitle", "", 1)
    engine.BATCH = 2
    engine._model = Model()

    segments = engine.transcribe(samples)

    # 短いものから順にまとめて渡す
    assert batches == [[16000, 32000], [144000]]
    assert [(s.start, s.end, s.text) for s in segments] == [
        (0.0, 9.0, "七年間でロスにも"),
        (10.0, 12.0, "友達できた"),
    ]


@pytest.mark.parametrize(("text", "sec"), [("90", 90), ("1:30", 90), ("01:01:30", 3690)])
def test_時刻を秒にする(text, sec):
    assert bench.parse_clock(text) == sec


def test_秒を時刻にする():
    assert bench.clock(3690.7) == "01:01:30"


def test_発言に話者を付ける():
    segments = [
        asr.Segment(0.0, 2.0, "a"),
        asr.Segment(2.0, 6.0, "b"),
        asr.Segment(10.0, 11.0, "c"),
    ]
    turns = [
        diarize.Turn(0.0, 2.5, "話者1"),
        diarize.Turn(2.5, 4.0, "話者2"),
        diarize.Turn(4.5, 6.0, "話者2"),
    ]
    assert diarize.assign_speakers(segments, turns) == ["話者1", "話者2", None]


def _fake_results():
    return {
        "source": "/x/定例.m4a",
        "start_sec": 600.0,
        "clip_sec": 90.0,
        "threads": 8,
        "num_speakers": None,
        "asr": [
            {
                "name": "fast",
                "description": "速いモデル",
                "load_sec": 1.0,
                "run_sec": 9.0,
                "rtf": 0.1,
                "cer": 0.05,
                "segments": [
                    {"start": 1.0, "end": 3.0, "text": "おはよう"},
                    {"start": 3.0, "end": 5.0, "text": "ございます"},
                    {"start": 70.0, "end": 72.0, "text": "次の議題"},
                ],
            },
            {"name": "broken", "description": "壊れたモデル", "error": "OSError: no"},
        ],
        "diarization": [
            {
                "name": "dz",
                "description": "話者分け",
                "load_sec": 0.1,
                "run_sec": 4.5,
                "rtf": 0.05,
                "speakers": 2,
                "turns": [
                    {"start": 0.0, "end": 6.0, "speaker": "話者1"},
                    {"start": 69.0, "end": 73.0, "speaker": "話者2"},
                ],
            }
        ],
    }


def test_比較の報告を書く():
    text = bench.report(_fake_results())

    assert "| 文字起こし | 速いモデル | 1 秒 | 9 秒 | 約 6 分 | 文字の誤り率 5.0% |" in text
    assert "失敗: OSError: no" in text
    assert "### 00:10:00〜00:11:00" in text
    assert "- **fast**: おはようございます" in text
    assert "### 00:11:00〜00:11:30" in text
    # 同じ話者の続きは 1 行にまとめる
    assert "- 00:10:01 **話者1**: おはようございます" in text
    assert "- 00:11:10 **話者2**: 次の議題" in text


def test_Gemini_の文字起こしを時刻を合わせて並べる():
    results = _fake_results()
    # Gemini の時刻は録音より 30 秒遅れている。切り出し（10:00 から 90 秒）の外の発言は並べない
    text = "\n".join(
        [
            "00:09:00",
            "山田: 前の話です。前の話です。",
            "00:10:31",
            "山田: おはようございます",
            "00:11:40",
            "鈴木: 次の議題に入ります",
            "00:13:30",
            "鈴木: 後の話です。後の話です。",
            "山田: 後の話です。後の話です。",
        ]
    )
    logs = []

    results["gemini"] = bench._gemini(text, results, logs.append)

    assert [(g["time_sec"], g["name"]) for g in results["gemini"]] == [
        (1.0, "山田"),
        (70.0, "鈴木"),
    ]
    assert logs == ["Gemini の時刻を -30 秒ずらして並べます。"]
    report = bench.report(results)
    assert "- **gemini**: 山田: おはようございます" in report
    assert "- **gemini**: 鈴木: 次の議題に入ります" in report
    # Gemini を渡さなければ並べない
    assert "**gemini**" not in bench.report(_fake_results())


class _FakeEngine:
    def __init__(self, name, fail=False):
        self.name = name
        self.description = name
        self.fail = fail
        self.unloaded = False

    def load(self):
        if self.fail:
            raise OSError("取得できません")

    def unload(self):
        self.unloaded = True

    def transcribe(self, samples):
        return [asr.Segment(0.0, 1.0, "テスト")]


@needs_ffmpeg
def test_候補を動かして結果を書く(tmp_path, monkeypatch):
    wav = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=3", str(wav)], check=True
    )
    engines = {"ok": _FakeEngine("ok"), "ng": _FakeEngine("ng", True)}
    monkeypatch.setattr(asr, "engines", lambda threads, hotwords=(): engines)
    monkeypatch.setattr(diarize, "diarizers", lambda threads: {})

    out = bench.run(
        wav,
        1.0,
        None,
        ["ok", "ng"],
        [],
        threads=2,
        reference="テスト",
        out_dir=tmp_path / "out",
        log=lambda *a: None,
    )

    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert data["clip_sec"] == pytest.approx(2.0, abs=0.1)
    assert data["asr"][0]["cer"] == 0.0
    assert data["asr"][1]["error"] == "OSError: 取得できません"
    assert (out / "report.md").exists()
    speed = (out / "speed.md").read_text(encoding="utf-8")
    assert "文字の誤り率 0.0%" in speed
    assert "テスト" not in speed  # 数字だけで、文字起こしの中身は入れない
    # 失敗した候補も含め、候補ごとにモデルを手放す
    assert engines["ok"].unloaded and engines["ng"].unloaded


@needs_ffmpeg
def test_切り出して読み込む(tmp_path):
    wav = tmp_path / "tone.m4a"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=5", str(wav)], check=True
    )
    samples = audio.load(wav, start=1.0, duration=2.0)
    assert samples.dtype == np.float32
    assert audio.duration_of(samples) == pytest.approx(2.0, abs=0.05)


@needs_ffmpeg
def test_音声の無いファイルはエラー(tmp_path):
    text = tmp_path / "a.m4a"
    text.write_text("音声ではない", encoding="utf-8")
    with pytest.raises(audio.AudioError):
        audio.load(text)


def test_モデルの置き場所(monkeypatch, tmp_path):
    monkeypatch.setenv(models.MODELS_ENV, str(tmp_path / "m"))
    assert models.models_dir() == tmp_path / "m"
    assert bench.bench_dir() == tmp_path / "bench"


def test_bench_の知らない名前はエラー(capsys):
    assert cli.main(["bench", "a.m4a", "--asr", "nope"]) == 1
    assert "--asr に知らない名前があります: nope" in capsys.readouterr().err


def test_bench_の時刻の書き方の誤りはエラー(capsys):
    assert cli.main(["bench", "a.m4a", "--asr", "", "--diarization", "", "--start", "x"]) == 1
    assert "時刻は" in capsys.readouterr().err


def test_bench_の正解ファイルが無ければエラー(tmp_path, capsys):
    missing = tmp_path / "missing.txt"
    assert cli.main(["bench", "a.m4a", "--reference", str(missing)]) == 1
    assert "正しい文字起こしを読めません" in capsys.readouterr().err
