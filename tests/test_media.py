import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from meeting import media


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("a.M4A", "audio"),
        ("a.wav", "audio"),
        ("a.mp4", "video"),
        ("a.webm", "video"),
        ("a.vtt", "text"),
        ("a.docx", None),
        ("a", None),
    ],
)
def test_拡張子で種類を決める(name, kind):
    assert media.kind_of(Path(name)) == kind


def test_ffprobe_の結果を読む():
    text = json.dumps(
        {"format": {"duration": "3600.5", "tags": {"creation_time": "2026-10-15T07:00:00.000000Z"}}}
    )
    info = media.parse_probe(text)
    assert info.duration_sec == 3600.5
    # 同じ時刻を、PC のタイムゾーンで持つ
    assert info.created_at == datetime(2026, 10, 15, 7, 0, tzinfo=UTC)
    assert info.created_at.utcoffset() == datetime(2026, 10, 15).astimezone().utcoffset()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        json.dumps({"format": {}}),
        json.dumps({"format": {"duration": "N/A", "tags": {"creation_time": "nope"}}}),
        json.dumps({"format": {"tags": {"creation_time": "2026-10-15T07:00:00"}}}),
    ],
)
def test_読めない値は空にする(text):
    assert media.parse_probe(text) == media.MediaInfo()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg が無い")
def test_本物の音声を_ffprobe_で読む(tmp_path):
    path = tmp_path / "tone.m4a"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2", str(path)],
        check=True,
    )
    info = media.probe(path)
    assert info.duration_sec == pytest.approx(2.0, abs=timedelta(milliseconds=200).total_seconds())


def test_ffprobe_が無ければ空(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert media.probe(tmp_path / "x.m4a") == media.MediaInfo()
