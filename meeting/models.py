"""文字起こしと話者分けのモデルを置く場所と、GitHub・Hugging Face からの取得。

モデルは PC の中だけの置き場（ホームの .kikikurabe\\models）に置く。
Hugging Face のモデルも、キャッシュ（ファイルへのリンクを使う）を通さず、ファイルそのものを置く。
Claude のデスクトップアプリから動かすと AppData の下が振り替えられ、リンクをたどれないことがあったため。
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from meeting.config import data_dir

MODELS_ENV = "KIKIKURABE_MODELS"

_SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

# 名前 → 取得元。.tar.bz2 は展開したフォルダ、それ以外はファイルそのものを返す
SHERPA_MODELS = {
    "reazonspeech-k2-v2": f"{_SHERPA}/asr-models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2",
    "parakeet-ja": f"{_SHERPA}/asr-models/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8.tar.bz2",
    "qwen3-asr-0.6b": f"{_SHERPA}/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
    "silero-vad": f"{_SHERPA}/asr-models/silero_vad.onnx",
    "pyannote-segmentation-3.0": f"{_SHERPA}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    "eres2net": f"{_SHERPA}/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
    "wespeaker-resnet34": f"{_SHERPA}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
}

# faster-whisper が読むファイルのうち、重みのほかの小さな設定。固定した版で決まる
_FASTER_WHISPER = ("config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json")

# 名前 → (Hugging Face のリポジトリ, 固定した版, 取ってくるファイルとその SHA-256（None は確かめない）)
HF_MODELS = {
    # faster-whisper が "large-v3-turbo" の名前で取ってくるリポジトリ（MIT）
    "whisper-large-v3-turbo": (
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        {
            "model.bin": "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
            **dict.fromkeys(_FASTER_WHISPER),
        },
    ),
    # kotoba-whisper v2.0 の faster-whisper 版（MIT）
    "kotoba-whisper-v2.0": (
        "kotoba-tech/kotoba-whisper-v2.0-faster",
        "f44edd35eaeb2274e85ac7b31fb2c6f59ff1c4bc",
        {
            "model.bin": "60d2bc2e33de9d43f2745be09caefe1161acab670f6796d4a750d8d848382b36",
            **dict.fromkeys(_FASTER_WHISPER),
        },
    ),
    # Qwen3-ASR 1.7B を sherpa-onnx 用に書き出したもの（Apache-2.0。Qwen と k2-fsa の公式ではない）。
    # デコーダーが 4GB あり GitHub に置けないので、sherpa-onnx の配布物には無い。
    # SHA-256 はこの版の manifest.json の値
    "qwen3-asr-1.7b": (
        "solavr/sherpa-onnx-qwen3-asr-1.7B-int8",
        "455608654fe097e55cc9ecac65fd83e53d2347c1",
        {
            "conv_frontend.onnx": "04e7cf82516a445c3dfb7d9662ca3231afb8220c14116c7cec83aedb0f3a8fd7",
            "encoder.int8.onnx": "d4a47f8aef45649486db25a12880e50a4844fe107f4f59adfee79170875c0b7f",
            "decoder.int8.onnx": "5873c56e5431830065bbc7814fe64e65608cb83c60cd346b0649524d0731db37",
            "decoder.int8.onnx.data": "92bdbc584e1bc4657cdb4de4cad10f336082a754a0e9ce52acab2f9050a88b20",
            "tokenizer/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            "tokenizer/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
            "tokenizer/tokenizer_config.json": "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
        },
    ),
    # Qwen3-ASR 1.7B を日本語向けに調整した Ruby-ASR の「字幕」版（Apache-2.0、bfloat16）。
    # 重みの SHA-256 は Hugging Face が記録している値。小さな設定のファイルは、固定した版で決まる
    "ruby-asr-1.7b": (
        "hshispeech/Ruby-ASR-1.7B",
        "22839f9416eeb4bf993e3f315d84cac33ab27a6f",
        {
            "subtitle/model-00001-of-00003.safetensors": "ba7a0b32d002c4ca1c9aa3fefe8de8807f9b7e5ee744a804b6ac3c66f8ff4f70",
            "subtitle/model-00002-of-00003.safetensors": "6839b2fb5aff6af3ba537fe3d166c1b682b73d6226fad5a25819b533c5bf29ce",
            "subtitle/model-00003-of-00003.safetensors": "4b45dd551d8ea372b3e488820ebf49e8a985bb37a8cb66f37a5b4581b59f9001",
            "subtitle/tokenizer.json": "0499602714160467f2d68b910651d6216020689f1e016be87a2d0019ee3baeab",
            **{
                f"subtitle/{name}": None
                for name in (
                    "added_tokens.json",
                    "chat_template.json",
                    "config.json",
                    "generation_config.json",
                    "merges.txt",
                    "model.safetensors.index.json",
                    "preprocessor_config.json",
                    "special_tokens_map.json",
                    "tokenizer_config.json",
                    "vocab.json",
                )
            },
        },
    ),
}


def models_dir() -> Path:
    override = os.environ.get(MODELS_ENV)
    if override:
        return Path(override)
    return data_dir() / "models"


def _target(url: str) -> Path:
    name = url.rsplit("/", 1)[1]
    return models_dir() / "sherpa-onnx" / name.removesuffix(".tar.bz2")


def ensure(name: str) -> Path:
    """モデルが無ければ取ってくる。展開したフォルダかファイルのパスを返す。"""
    url = SHERPA_MODELS[name]
    target = _target(url)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"モデルを取得しています: {name}", file=sys.stderr)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        download = Path(tmp) / url.rsplit("/", 1)[1]
        _download(url, download)
        if url.endswith(".tar.bz2"):
            extracted = Path(tmp) / "extracted"
            with tarfile.open(download, "r:bz2") as tar:
                tar.extractall(extracted, filter="data")
            (only,) = extracted.iterdir()
            only.rename(target)
        else:
            download.rename(target)
    return target


def _download(url: str, dest: Path, attempts: int = 5) -> None:
    """大きなファイルは途中で切れることがあるので、続きから取り直す。"""
    for attempt in range(1, attempts + 1):
        done = dest.stat().st_size if dest.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if done and response.status != 206:
                    done = 0  # 続きからに対応していないので、はじめから
                with dest.open("ab" if done else "wb") as f:
                    shutil.copyfileobj(response, f)
            return
        except OSError:
            if attempt == attempts:
                raise


def ensure_hf(name: str) -> Path:
    """Hugging Face の決まった版から決まったファイルだけを取ってきて、中身を確かめる。フォルダを返す。"""
    repo, revision, files = HF_MODELS[name]
    target = models_dir() / "huggingface" / repo.replace("/", "--")
    checked = target / f".checked-{revision}"
    if checked.exists():
        return target
    from huggingface_hub import hf_hub_download

    print(f"モデルを取得しています: {name}", file=sys.stderr)
    for path, digest in files.items():
        file = target / path
        if file.exists() and (digest is None or _sha256(file) == digest):
            continue
        hf_hub_download(
            repo, path, revision=revision, local_dir=target, force_download=file.exists()
        )
        if digest is not None and _sha256(file) != digest:
            file.unlink()
            raise OSError(
                f"取得したモデルのファイルが壊れていました: {name} の {path}。"
                "もう一度実行すると取り直します"
            )
    checked.touch()
    return target


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
