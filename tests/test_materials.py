import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from meeting import materials  # noqa: E402
from meeting.meeting import InputFile  # noqa: E402

JST = timezone(timedelta(hours=9))
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg が無い")


def _thumbs(values):
    return np.stack(
        [np.full((materials.THUMB_H, materials.THUMB_W), v, np.float32) for v in values]
    )


def test_画面が切り替わって落ち着いたところを選ぶ():
    # 0〜2 秒: 黒、3 秒: 切り替わりの途中、4〜6 秒: 白、7 秒: ごくわずかな変化
    thumbs = _thumbs([0, 0, 0, 0.5, 1, 1, 1, 0.99])
    assert materials.change_points(thumbs) == [0, 4]
    assert materials.change_points(np.zeros((0, 90, 160), np.float32)) == []


def test_白地に文字だけの資料の切り替わりも見つける():
    rng = np.random.default_rng(0)
    white = np.ones((materials.THUMB_H, materials.THUMB_W), np.float32)
    first, second = white.copy(), white.copy()
    first[30:33, 20:120] = 0  # 見出し 1 行（全体の 2% ほど）
    second[50:53, 20:100] = 0
    # 圧縮の揺らぎ程度の小さな違いは切り替わりにしない
    frames = [first + rng.normal(0, 0.02, white.shape).astype(np.float32) for _ in range(5)]
    frames += [second] * 5
    assert materials.change_points(np.stack(frames)) == [0, 5]


def test_日本語の文字の間の空白を消す():
    assert materials.tidy("売 上 の 推 移\n\n  Q3 前年比 120% \n") == "売上の推移\nQ3 前年比120%"
    assert materials.tidy("第 1 四 半 期 売 上 高 1 億 2000 万 円") == "第1四半期売上高1億2000万円"


def test_チャットの書き出しを読む():
    sbv = "﻿0:00:12.000,0:00:12.000\n山田 太郎: 資料はこちら https://example.com\n\n0:01:05.500,0:01:05.500\n了解です\n"
    chat = materials.read_chat(sbv, offset=30)
    assert chat == [
        materials.ChatMessage(42, "山田 太郎", "資料はこちら https://example.com"),
        materials.ChatMessage(95, "", "了解です"),
    ]


def test_資料とチャットの書式():
    md = materials.render(
        "定例",
        [materials.Slide(65, "売上の推移")],
        [materials.ChatMessage(70, "山田", "了解")],
    )
    assert "### [00:01:05] 1 枚目" in md
    assert "```text\n売上の推移\n```" in md
    assert "- [00:01:10] **山田**: 了解" in md


@needs_ffmpeg
def test_録画から資料を読み取る(tmp_path):
    video = tmp_path / "rec.mp4"
    # 赤 3 秒 → 青 3 秒 → 赤 3 秒（同じ資料にもう一度戻る）→ 黒 3 秒（文字の無い画面）
    parts = []
    for color in ["red", "blue", "red", "black"]:
        parts += ["-f", "lavfi", "-i", f"color=c={color}:s=320x180:d=3:r=5"]
    subprocess.run(
        ["ffmpeg", "-v", "error", *parts, "-filter_complex", "concat=n=4:v=1:a=0", str(video)],
        check=True,
    )

    def fake_ocr(rgba, width, height):
        pixels = np.frombuffer(rgba, np.uint8).reshape(height, width, 4)
        r, g, b = pixels[..., :3].mean(axis=(0, 1))
        if r > 128:
            return "赤 い 資 料 の 文 字 で す 、 売 上 の 推 移 を 示 し ま す"
        if b > 128:
            return "青い資料の文字です、来期の計画を説明します"
        return ""

    t0 = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    inp = InputFile(video, "video", 1, t0, duration_sec=12, created_at=t0 + timedelta(seconds=60))
    slides, chat = materials.run(tmp_path, "定例", t0, [inp], log=lambda m: None, ocr=fake_ocr)

    assert [round(s.time) for s in slides] == [60, 63, 66]
    assert slides[0].text == "赤い資料の文字です、売上の推移を示します"
    assert chat == []
    assert (tmp_path / "materials.md").exists()
    assert (tmp_path / "materials.json").exists()


@needs_ffmpeg
def test_映像の無いファイルは読まない(tmp_path):
    audio = tmp_path / "a.webm"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", str(audio)], check=True
    )
    assert materials.video_size(audio) is None


def test_録画もチャットも無ければ何もしない(tmp_path):
    inp = InputFile(Path("a.m4a"), "audio", 1, datetime.now(JST))
    assert materials.run(tmp_path, "t", datetime.now(JST), [inp], ocr=lambda *a: "") == ([], [])
    assert not (tmp_path / "materials.md").exists()


def test_名前の札の行を除く():
    names = ["山田 太郎", "すずき", "Alice"]

    assert materials.is_name_line("山田 太郎", names)
    assert materials.is_name_line("山田太郎 (あなた)", names)
    # OCR の濁点の読み違い
    assert materials.is_name_line("ずすき", names)
    assert materials.is_name_line("Alice (You)", names)
    assert not materials.is_name_line("山田の提案", names)
    assert not materials.is_name_line("担当: 山田 太郎さん", names)
    assert not materials.is_name_line("質疑応答", names)
    assert materials.strip_names("売上の推移\n山田 太郎", names) == "売上の推移"


def test_名前の札だけの画面は資料に残さない(tmp_path, monkeypatch):
    monkeypatch.setattr(materials, "video_size", lambda path: (320, 180))
    monkeypatch.setattr(materials, "thumbnails", lambda path: None)
    monkeypatch.setattr(materials, "change_points", lambda thumbs: [1, 2, 3])
    monkeypatch.setattr(materials, "frame_rgba", lambda path, sec, size: bytes([sec]))
    texts = {1: "山田 太郎", 2: "売上の推移\n前年比 120%\nすずき", 3: "すずき (あなた)"}

    slides = materials.read_slides(
        Path("rec.mp4"),
        0.0,
        lambda rgba, w, h: texts[rgba[0]],
        lambda m: None,
        ["山田 太郎", "すずき"],
    )

    assert slides == [materials.Slide(2, "売上の推移\n前年比120%")]
