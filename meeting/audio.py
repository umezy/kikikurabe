"""録音・録画を、文字起こしと話者分けに使う形（16 kHz・モノラル・float32）で読み込む。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


class AudioError(Exception):
    """音声を読み込めないときのエラー。"""


def load(path: Path, start: float = 0.0, duration: float | None = None) -> np.ndarray:
    """ffmpeg で読み込む。start（秒）から duration 秒だけを切り出せる。"""
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise AudioError("ffmpeg が見つかりません。docs/setup.md の手順で入れてください。")
    cmd = [exe, "-v", "error", "-nostdin"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as e:
        message = e.stderr.decode("utf-8", errors="replace").strip()
        raise AudioError(f"音声を読み込めません: {path}\n{message}") from e
    samples = np.frombuffer(result.stdout, dtype=np.float32)
    if samples.size == 0:
        raise AudioError(f"音声が入っていません: {path}")
    return samples


def duration_of(samples: np.ndarray) -> float:
    return samples.size / SAMPLE_RATE
