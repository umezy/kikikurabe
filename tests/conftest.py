import pytest

from meeting import config


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """設定ファイルと手元のデータを、テストごとの一時的な場所に切り離す。"""
    monkeypatch.setenv("KIKIKURABE_CONFIG", str(tmp_path / "config" / "config.toml"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    # モデル・声の特徴も、本物のホームの .kikikurabe に書かない
    monkeypatch.setenv("KIKIKURABE_MODELS", str(tmp_path / "local" / "models"))
    # 本物の辞書ではなく、テストごとの辞書（無ければ空）を読む
    monkeypatch.setenv("KIKIKURABE_DICTIONARY", str(tmp_path / "words.md"))
    # Windows では本物のドキュメントフォルダを返すので、テストでは一時フォルダに差し替える
    monkeypatch.setattr(config, "documents_dir", lambda: tmp_path / "home" / "Documents")
