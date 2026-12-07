import io
import json
import os
import sys
from datetime import datetime

import pytest

from meeting import cli, config, media


@pytest.fixture
def no_ffprobe(monkeypatch):
    monkeypatch.setattr(media, "ffprobe_available", lambda: False)
    monkeypatch.setattr(media, "probe", lambda path: media.MediaInfo())


def test_process_で会議フォルダができる(tmp_path, capsys, no_ffprobe):
    audio = tmp_path / "週次定例.m4a"
    audio.write_bytes(b"abc")
    ts = datetime(2026, 10, 15, 16, 0).timestamp()
    os.utime(audio, (ts, ts))
    out = tmp_path / "out"

    assert cli.main(["process", str(audio), "--output", str(out), "--no-transcribe"]) == 0

    folders = list(out.iterdir())
    assert [f.name for f in folders] == ["2026-10-15_1600_週次定例"]
    data = json.loads((folders[0] / "meeting.json").read_text(encoding="utf-8"))
    assert data["title"] == "週次定例"
    assert data["inputs"][0]["kind"] == "audio"
    captured = capsys.readouterr()
    assert "会議フォルダを作りました" in captured.out
    assert "ffprobe が見つからない" in captured.err


def test_process_は会議名と既定の保存先を使う(tmp_path, no_ffprobe):
    audio = tmp_path / "rec.wav"
    audio.write_bytes(b"abc")

    assert cli.main(["process", str(audio), "--title", "顧客/打ち合わせ", "--no-transcribe"]) == 0

    folders = list(config.default_output_dir().iterdir())
    assert len(folders) == 1
    assert folders[0].name.endswith("_顧客_打ち合わせ")


def test_process_の入力エラーは終了コード1(tmp_path, capsys, no_ffprobe):
    assert cli.main(["process", str(tmp_path / "無い.m4a")]) == 1
    assert "エラー: ファイルが見つかりません" in capsys.readouterr().err


def test_config_init_で設定ファイルを作る(capsys):
    assert cli.main(["config", "--init"]) == 0
    out = capsys.readouterr().out
    assert "設定ファイルを作りました" in out
    assert "辞書: " in out and "（0 語）" in out
    assert config.config_path().exists()

    assert cli.main(["config", "--init"]) == 0
    out = capsys.readouterr().out
    assert "設定ファイルはすでにあります" in out and "辞書を作りました" not in out


def test_config_init_で辞書の雛形を作る(tmp_path, capsys):
    from meeting import dictionary

    path = dictionary.dictionary_path()
    assert not path.exists()
    assert cli.main(["config"]) == 0
    assert "まだ無い" in capsys.readouterr().out

    assert cli.main(["config", "--init"]) == 0
    assert f"辞書を作りました: {path}" in capsys.readouterr().out
    assert "| 正しい書き方 | 読み |" in path.read_text(encoding="utf-8")
    assert dictionary.load(path) == []

    # あるときは書き換えない
    path.write_text(
        path.read_text(encoding="utf-8") + "| 斉藤 | さいとう | 斎藤 | 人名 | |\n", encoding="utf-8"
    )
    assert cli.main(["config", "--init"]) == 0
    assert len(dictionary.load(path)) == 1


def test_壊れた設定ファイルは終了コード1(capsys):
    path = config.config_path()
    path.parent.mkdir(parents=True)
    path.write_text("output_dir = [", encoding="utf-8")

    assert cli.main(["config"]) == 1
    assert "エラー: 設定ファイルを読めません" in capsys.readouterr().err


def test_config_で辞書の場所と語数を表示する(tmp_path, monkeypatch, capsys):
    path = tmp_path / "words.md"
    path.write_text(
        "| 正しい書き方 | 読み | よくある聞き間違い | 種類 | メモ |\n|---|---|---|---|---|\n"
        "| 斉藤 | さいとう | 斎藤 | 人名 | |\n",
        encoding="utf-8",
    )
    assert cli.main(["config"]) == 0
    assert f"辞書: {path}（1 語）" in capsys.readouterr().out


def test_パイプへの出力も_UTF8_にする(tmp_path, monkeypatch, no_ffprobe):
    # Windows でパイプに書き出すときは cp932 になる。スキルの Claude が読めるように UTF-8 にする
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp932"))
    audio = tmp_path / "定例🎤.m4a"
    audio.write_bytes(b"abc")

    assert (
        cli.main(["process", str(audio), "--output", str(tmp_path / "out"), "--no-transcribe"]) == 0
    )

    sys.stdout.flush()
    assert "会議フォルダを作りました" in raw.getvalue().decode("utf-8")
    assert "🎤" in raw.getvalue().decode("utf-8")


def test_相対パスの保存先も絶対パスで表示する(tmp_path, monkeypatch, capsys, no_ffprobe):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rec.wav").write_bytes(b"abc")

    assert cli.main(["process", "rec.wav", "--output", "out", "--no-transcribe"]) == 0

    assert str(tmp_path / "out") in capsys.readouterr().out


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], ["qwen3-asr-1.7b", "qwen3-asr"]),
        (["--quick"], ["qwen3-asr"]),
        (["--cross-check", ""], []),
        (["--cross-check", "qwen3-asr-1.7b, parakeet-ja"], ["qwen3-asr-1.7b"]),
    ],
)
def test_突き合わせのモデルを処理のたびに選ぶ(
    tmp_path, monkeypatch, capsys, no_ffprobe, options, expected
):
    pytest.importorskip("numpy")
    from meeting import transcript

    used = {}

    def fake_run(*args, cross_check=(), **kwargs):
        used["cross_check"] = list(cross_check)
        raise _Stop

    monkeypatch.setattr(transcript, "run", fake_run)
    from meeting import meeting

    read_inputs = meeting.read_inputs
    monkeypatch.setattr(
        meeting,
        "read_inputs",
        lambda paths: read_inputs(paths, probe=lambda path: media.MediaInfo(duration_sec=1800.0)),
    )
    audio = tmp_path / "rec.wav"
    audio.write_bytes(b"abc")

    with pytest.raises(_Stop):
        cli.main(["process", str(audio), "--output", str(tmp_path / "out"), *options])

    assert used["cross_check"] == expected
    assert "録音 30 分を処理します" in capsys.readouterr().out


def test_知らない突き合わせのモデルはエラー(tmp_path, capsys, no_ffprobe):
    pytest.importorskip("numpy")
    audio = tmp_path / "rec.wav"
    audio.write_bytes(b"abc")
    assert (
        cli.main(["process", str(audio), "--output", str(tmp_path / "o"), "--cross-check", "x"])
        == 1
    )
    assert "突き合わせのモデル" in capsys.readouterr().err
