from pathlib import Path

import pytest

from meeting import config


def test_ファイルが無ければ既定値():
    cfg = config.load()
    assert cfg.output_dir == Path.home() / "Documents" / "kikikurabe"
    assert cfg.keep_audio_days == 30
    assert cfg.models.cross_check is None


def test_初期の設定ファイルを書いて読み戻せる():
    path, created = config.write_default()
    assert created
    assert path == config.config_path()
    cfg = config.load(path)
    assert cfg.output_dir == config.default_output_dir()
    assert cfg.models.transcription == ""
    # 書かなければ既定のモデルで突き合わせる
    assert cfg.models.cross_check is None

    _, created_again = config.write_default()
    assert not created_again


def test_windows_のパスをそのまま書ける(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(
        "output_dir = 'C:\\Users\\taro\\Documents\\minutes'\nkeep_audio_days = 0\n",
        encoding="utf-8",
    )
    cfg = config.load(path)
    assert str(cfg.output_dir).endswith("minutes")
    assert "\\Users\\taro" in str(cfg.output_dir) or "/Users/taro" in str(cfg.output_dir)
    assert cfg.keep_audio_days == 0


def test_引用符を含むパスも書き出せる():
    assert config._toml_string("C:\\it's") == '"C:\\\\it\'s"'
    assert config._toml_string("C:\\x") == "'C:\\x'"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            '[models]\ncross_check = ["qwen3-asr", "reazonspeech-k2"]\n',
            ("qwen3-asr", "reazonspeech-k2"),
        ),
        ("[models]\ncross_check = []\n", ()),
    ],
)
def test_突き合わせのモデル(tmp_path, text, expected):
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    assert config.load(path).models.cross_check == expected


@pytest.mark.parametrize(
    "text",
    [
        "[models]\ncross_check = 'qwen3-asr'\n",
        "[models]\ncross_check = [1]\n",
        "output_dri = 'x'\n",
        "keep_audio_days = -1\n",
        "keep_audio_days = true\n",
        "output_dir = ''\n",
        "[models]\nwhisper = 'x'\n",
        "output_dir = 'x\n",
    ],
)
def test_おかしな設定はエラー(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(config.ConfigError):
        config.load(path)


def test_PC_のデータはホームの_kikikurabe_に置く(monkeypatch):
    monkeypatch.delenv("KIKIKURABE_CONFIG")
    monkeypatch.delenv("KIKIKURABE_MODELS")
    from meeting import models, voices

    home = Path.home() / ".kikikurabe"
    assert config.config_path() == home / "config.toml"
    assert models.models_dir() == home / "models"
    assert voices.voices_dir() == home / "voices"


def test_辞書はリポジトリではなくホームの_kikikurabe_に置く(monkeypatch):
    monkeypatch.delenv("KIKIKURABE_DICTIONARY")
    from meeting import dictionary

    assert dictionary.dictionary_path() == Path.home() / ".kikikurabe" / "words.md"
