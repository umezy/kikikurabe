"""設定ファイル（TOML）の読み込みと、初期の設定ファイルの書き出し。"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "kikikurabe"
CONFIG_ENV = "KIKIKURABE_CONFIG"
DEFAULT_KEEP_AUDIO_DAYS = 30


class ConfigError(Exception):
    """設定ファイルが読めない、または中身がおかしいときのエラー。"""


@dataclass(frozen=True)
class Models:
    transcription: str = ""
    diarization: str = ""
    # 突き合わせに使う文字起こしのモデル。None なら既定、空なら突き合わせない
    cross_check: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Config:
    output_dir: Path
    keep_audio_days: int = DEFAULT_KEEP_AUDIO_DAYS
    models: Models = field(default_factory=Models)


def data_dir() -> Path:
    """PC の中だけに置くもの（設定・モデル・声の特徴・bench の結果）の置き場。ホームの .kikikurabe。

    Windows の AppData の下に置かないのは、Claude のデスクトップアプリから動かしたときに
    AppData への書き込みがアプリ専用の場所に振り替えられ、ふつうのターミナルからは見えなくなるため。
    """
    return Path.home() / ".kikikurabe"


def config_path() -> Path:
    """設定ファイルの場所。環境変数 KIKIKURABE_CONFIG があればそちらを使う。"""
    override = os.environ.get(CONFIG_ENV)
    if override:
        return Path(override)
    return data_dir() / "config.toml"


def documents_dir() -> Path:
    """ドキュメントフォルダ。Windows では OneDrive などに移した場合も、その移した先を返す。"""
    if sys.platform == "win32":
        import ctypes

        buf = ctypes.create_unicode_buffer(260)
        # CSIDL_PERSONAL（ドキュメント）の、いまの場所
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:
            return Path(buf.value)
    return Path.home() / "Documents"


def default_output_dir() -> Path:
    return documents_dir() / APP_NAME


def load(path: Path | None = None) -> Config:
    """設定を読む。ファイルが無ければ既定値を返す。"""
    path = path or config_path()
    if not path.exists():
        return Config(output_dir=default_output_dir())
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"設定ファイルを読めません: {path}\n{e}") from e
    return _from_dict(data, path)


def _from_dict(data: dict, path: Path) -> Config:
    unknown = set(data) - {"output_dir", "keep_audio_days", "models"}
    if unknown:
        raise ConfigError(
            f"設定ファイルに知らない項目があります: {', '.join(sorted(unknown))}（{path}）"
        )

    output_dir = data.get("output_dir")
    if output_dir is None:
        resolved_dir = default_output_dir()
    elif isinstance(output_dir, str) and output_dir.strip():
        resolved_dir = Path(os.path.expandvars(output_dir.strip())).expanduser()
    else:
        raise ConfigError(f"output_dir には保存先フォルダのパスを文字で書いてください（{path}）")

    keep = data.get("keep_audio_days", DEFAULT_KEEP_AUDIO_DAYS)
    if not isinstance(keep, int) or isinstance(keep, bool) or keep < 0:
        raise ConfigError(f"keep_audio_days には 0 以上の整数を書いてください（{path}）")

    models_data = data.get("models", {})
    if not isinstance(models_data, dict):
        raise ConfigError(f"[models] の書き方が違います（{path}）")
    allowed = {"transcription", "diarization", "cross_check"}
    unknown_models = set(models_data) - allowed
    if unknown_models:
        names = ", ".join(sorted(unknown_models))
        raise ConfigError(f"[models] に知らない項目があります: {names}（{path}）")
    models_data = dict(models_data)
    cross_check = models_data.pop("cross_check", None)
    for key, value in models_data.items():
        if not isinstance(value, str):
            raise ConfigError(f"models.{key} は文字で書いてください（{path}）")
    if cross_check is not None:
        if not isinstance(cross_check, list) or not all(isinstance(v, str) for v in cross_check):
            raise ConfigError(
                f'models.cross_check はモデルの名前の並び（["qwen3-asr", …]）で書いてください（{path}）'
            )
        cross_check = tuple(cross_check)
    models = Models(**models_data, cross_check=cross_check)

    return Config(output_dir=resolved_dir, keep_audio_days=keep, models=models)


TEMPLATE = """\
# ききくらべ（kikikurabe）の設定
# パスは '...' で囲むと、Windows の \\ をそのまま書けます。

# 議事録と発言録の保存先
output_dir = {output_dir}

# 文字起こしが済んだ音声を残す日数（0 にすると残さない）
keep_audio_days = {keep_audio_days}

[models]
# 文字起こしと話者分けのモデル（空なら既定。名前は `meeting bench` の候補と同じ）
transcription = ""
diarization = ""
# 同じ録音をほかのモデルでも文字にし、Claude に突き合わせてもらって誤りを減らす。
# 書かなければ既定（qwen3-asr-1.7b と qwen3-asr）。[] にすると突き合わせない
# cross_check = ["qwen3-asr-1.7b", "qwen3-asr"]
"""


def _toml_string(value: str) -> str:
    """TOML の文字列として書く。' を含まなければリテラル文字列にして \\ をそのまま残す。"""
    if "'" not in value and "\n" not in value:
        return f"'{value}'"
    return json.dumps(value, ensure_ascii=False)


def write_default(path: Path | None = None) -> tuple[Path, bool]:
    """初期の設定ファイルを書く。すでにあれば書き換えない。(パス, 新しく書いたか) を返す。"""
    path = path or config_path()
    if path.exists():
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True)
    text = TEMPLATE.format(
        output_dir=_toml_string(str(default_output_dir())),
        keep_audio_days=DEFAULT_KEEP_AUDIO_DAYS,
    )
    path.write_text(text, encoding="utf-8")
    return path, True
