import json
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone

import pytest

np = pytest.importorskip("numpy")

from meeting import asr, ocr, screen  # noqa: E402
from meeting.meeting import InputFile  # noqa: E402
from meeting.transcript import SELF_SPEAKER, Utterance  # noqa: E402

JST = timezone(timedelta(hours=9))
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg が無い")

GREEN = (35, 165, 90)  # Discord の話している人の縁
BLUE = (138, 180, 248)  # Meet の青
# 名前の代わりに、横長の白い四角を置く。縦横の比で誰か分かるようにする
NAMES = {3: "山田太郎", 5: "佐藤花子", 7: "鈴木一郎", 9: "あなた"}


def fake_ocr(rgb):
    """白い四角を、縦横の比に応じた名前の行として読む。"""
    lines = []
    for group in screen.components(rgb.min(axis=2) > 200):
        x0 = min(s for _, s, _ in group)
        x1 = max(e for _, _, e in group)
        y0 = min(y for y, _, _ in group)
        y1 = max(y for y, _, _ in group) + 1
        ratio = round((x1 - x0) / (y1 - y0))
        if ratio in NAMES:
            lines.append(ocr.Line(NAMES[ratio], x0, y0, x1 - x0, y1 - y0))
    return lines


def blank(w=640, h=360, color=(0, 0, 0)):
    return np.full((h, w, 3), color, np.uint8)


def put_label(frame, x, y, ratio, h=10):
    frame[y : y + h, x : x + ratio * h] = 255


def put_border(frame, x0, y0, x1, y1, color, t=4):
    frame[y0 : y0 + t, x0:x1] = color
    frame[y1 - t : y1, x0:x1] = color
    frame[y0:y1, x0 : x0 + t] = color
    frame[y0:y1, x1 - t : x1] = color


def put_ring(frame, cx, cy, r, color, t=3):
    yy, xx = np.mgrid[: frame.shape[0], : frame.shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    frame[(d <= r) & (d > r - t)] = color
    frame[d <= r - t - 1] = (120, 100, 90)  # アイコンの絵


# --- 名前の文字 ---


def test_名前を整える():
    assert screen.clean("田 中 一 郎") == "田中一郎"
    assert screen.clean("| taro “bluebird” yamada —") == "taro “bluebird” yamada"
    assert screen.clean("し") == ""  # 1 文字は名前とみなさない
    assert screen.clean("16:57 | abc-defg-hij") == ""  # Meet の画面の時計
    assert screen.clean("— —") == ""


def test_自分の枠の名前():
    assert screen.is_self("あなた")
    assert screen.is_self("You")
    assert screen.is_self("鈴木（あなた）")
    assert not screen.is_self("山田")


def test_表記ゆれをそろえ_分かっている名前に寄せる():
    counts = Counter({"佐藤花子": 10, "佐藤花了": 2, "山田太朗": 5, "あなた": 3, "さぐら": 4})
    unified = screen.unify(counts, known=["山田 太郎", "さくら", "鈴木"])
    assert unified["佐藤花了"] == "佐藤花子"
    assert unified["山田太朗"] == "山田 太郎"
    assert unified["さぐら"] == "さくら"  # 3 字のうち 1 字の読み違い
    assert unified["あなた"] == SELF_SPEAKER
    # 似た名前が 2 人いれば、どちらにも寄せない
    assert (
        screen.unify(Counter({"山田太朗": 1}), known=["山田太郎", "山田太一"])["山田太朗"]
        == "山田太朗"
    )


def test_OCR_ごとに読みやすい大きさに広げる():
    seen = []

    def engine(rgb):
        seen.append(rgb.shape[:2])
        return [ocr.Line("山田", 20, 10, 40, 20)]

    engine.preferred_height = ocr.WINDOWS_HEIGHT
    image = np.zeros((50, 100, 3), np.uint8)
    lines = screen.read_lines(engine, image, left=5, top=7, frame_h=1080)
    assert seen == [(100, 200)]  # 1080p は 2 倍
    assert lines == [ocr.Line("山田", 15, 12, 20, 10)]
    screen.read_lines(engine, image, frame_h=720)
    assert seen[-1] == (150, 300)  # 720p は 3 倍
    del engine.preferred_height  # Tesseract と同じ扱い
    screen.read_lines(engine, image, frame_h=1080)
    assert seen[-1] == (50, 100)


def test_画面ごとの名前を区間にする():
    samples = [
        ("山田",),
        ("山田",),
        (),
        ("山田",),
        ("佐藤",),
        ("佐藤",),
        ("佐藤",),
        ("佐藤", "山田"),
    ]
    turns = screen.to_turns(samples, fps=2)
    assert turns == [
        screen.Turn(0.0, 2.0, "山田"),  # 0.5 秒の途切れはつなぐ
        screen.Turn(2.0, 4.0, "佐藤"),
        screen.Turn(3.5, 4.0, "山田"),  # 1.5 秒空いたら別の区間
    ]


# --- Meet の録画 ---


def test_Meet_の録画は左下の名前を読む():
    frame = blank()
    put_ring(frame, 320, 180, 40, (200, 200, 200))
    put_label(frame, 10, 342, 3)
    reader = screen.RecordingReader(fake_ocr)
    assert reader(frame) == ("山田太郎",)
    assert reader(frame) == ("山田太郎",)
    assert len(reader.cache) == 1  # 同じ見た目なら OCR は 1 度だけ


def test_映像の中の文字は名前としない():
    frame = blank()
    put_label(frame, 200, 342, 5)  # 左端から離れた文字
    assert screen.RecordingReader(fake_ocr)(frame) == ()


def test_画面共有の間は右の枠の名前を読む():
    frame = blank()
    frame[60:300, 20:470] = (240, 240, 240)  # 共有している資料
    put_label(frame, 10, 342, 7)  # 資料の左下の文字（読まない）
    frame[135:225, 481:640] = (17, 17, 17)  # 右側の枠
    put_label(frame, 488, 208, 5)
    assert screen.side_tile(frame)
    assert screen.RecordingReader(fake_ocr)(frame) == ("佐藤花子",)


# --- 縁が光る画面 ---


def test_光る縁を見つけ_塗りつぶしは除く():
    frame = blank(color=(40, 40, 45))
    put_border(frame, 40, 40, 300, 190, GREEN)
    frame[250:280, 400:500] = GREEN  # 緑のボタン
    put_ring(frame, 560, 300, 20, GREEN)
    boxes = screen.glow_boxes(frame, screen.GLOWS[0])
    assert len(boxes) == 2
    big = max(boxes, key=lambda b: b[2] - b[0])
    assert big[0] <= 40 and big[2] >= 296 and big[1] <= 40 and big[3] >= 186
    assert screen.glow_boxes(frame, screen.GLOWS[1]) == []


def test_光っている枠の左下の名前を読む():
    frame = blank(color=(40, 40, 45))
    for x0, ratio in [(20, 3), (330, 5)]:
        frame[40:200, x0 : x0 + 290] = (70, 70, 80)
        put_label(frame, x0 + 8, 180, ratio)
    put_border(frame, 330, 40, 620, 200, BLUE)
    assert screen.GlowReader(fake_ocr)(frame) == ("佐藤花子",)


def test_光っているアイコンの右の名前を読む():
    frame = blank(color=(43, 45, 49))
    for cy, ratio in [(60, 3), (110, 5), (160, 7)]:
        put_ring(frame, 40, cy, 16, (43, 45, 49))
        put_label(frame, 70, cy - 5, ratio)
    put_ring(frame, 40, 110, 16, GREEN)
    put_ring(frame, 40, 160, 16, GREEN)
    assert screen.GlowReader(fake_ocr)(frame) == ("佐藤花子", "鈴木一郎")


# --- 発言との突き合わせ ---


def _talk(lag=0.0):
    """山田さんと佐藤さんが交互に話す（長さはまちまち）。画面は lag 秒遅れて替わる。"""
    us, turns = [], []
    start = 0.0
    for k, length in enumerate([5, 3, 8, 4, 6, 2, 9, 5, 3, 7, 4, 6]):
        name = "山田" if k % 2 == 0 else "佐藤"
        words = tuple(asr.Word(start + j, start + j + 1.0, "あ") for j in range(length))
        us.append(Utterance(start, start + length, f"話者{name}", "あ" * length, words))
        turns.append(screen.Turn(start + lag, start + length + lag, name))
        start += length
    return us, turns


def test_画面の表示の遅れを推定する():
    us, turns = _talk(lag=1.25)
    assert screen.estimate_lag(us, turns) == pytest.approx(1.25, abs=0.3)
    # 別のファイルの録画は、開始時刻の誤差を見込んで広く探す
    us, turns = _talk(lag=-17.0)
    turns = [screen.Turn(t.start, t.end, t.name) for t in turns if t.start >= 0]
    assert screen.estimate_lag(us, turns, span=60) == pytest.approx(-17.0, abs=0.3)
    assert screen.estimate_lag(us, []) == screen.DEFAULT_LAG


def test_発言ごとと話者ごとの名前():
    us, turns = _talk(lag=0.5)
    names = screen.utterance_names(us, turns, lag=0.5)
    assert names[0] == "山田" and names[1] == "佐藤"
    best = screen.best_names(screen.speaker_votes(us, turns, lag=0.5))
    assert best["話者山田"][0] == "山田" and best["話者山田"][2]

    # 2 人が同時に光っていた発言には付けない
    both = [screen.Turn(0, 5, "山田"), screen.Turn(0, 5, "佐藤")]
    assert screen.utterance_names(us[:1], both, lag=0.0) == {}


# --- 録画から読む ---


def _encode(path, frames, fps=10):
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-y", str(path)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


def _input(path, start, duration):
    return InputFile(path, "video", 1, start, duration_sec=duration, created_at=start)


@needs_ffmpeg
def test_Meet_の録画から話している人を読む(tmp_path):
    frames = []
    for ratio in (3, 5):
        f = blank()
        put_ring(f, 320, 180, 40, (200, 200, 200))
        put_label(f, 10, 342, ratio)
        frames += [f] * 30
    video = tmp_path / "rec.mp4"
    _encode(video, frames)
    t0 = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    main = _input(video, t0, 6.0)
    turns = screen.run(tmp_path, t0, [main], main, engine=fake_ocr, log=lambda m: None)
    assert [(round(t.start), round(t.end), t.name) for t in turns] == [
        (0, 3, "山田太郎"),
        (3, 6, "佐藤花子"),
    ]
    data = json.loads((tmp_path / screen.SPEAKING_JSON).read_text(encoding="utf-8"))
    assert data["layout"] == screen.RECORDING and data["same_as_main"]
    loaded, same = screen.load(tmp_path)
    assert loaded == turns and same


@needs_ffmpeg
def test_光る縁の画面録画から話している人を読む(tmp_path):
    frames = []
    for lit in (0, 1, None):
        f = blank(color=(40, 40, 45))
        for k, ratio in enumerate((3, 5)):
            x0 = 20 + k * 310
            f[40:200, x0 : x0 + 290] = (70, 70, 80)
            put_label(f, x0 + 8, 180, ratio)
            if lit == k:
                put_border(f, x0, 40, x0 + 290, 200, GREEN, t=6)
        frames += [f] * 20
    video = tmp_path / "screen.mp4"
    _encode(video, frames)
    t0 = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    audio = InputFile(tmp_path / "a.m4a", "audio", 1, t0, duration_sec=6.0, created_at=t0)
    # 録画は録音の 10 秒後に始まった
    rec = _input(video, t0 + timedelta(seconds=10), 6.0)
    turns = screen.run(tmp_path, t0, [audio, rec], audio, engine=fake_ocr, log=lambda m: None)
    assert [(round(t.start), round(t.end), t.name) for t in turns] == [
        (10, 12, "山田太郎"),
        (12, 14, "佐藤花子"),
    ]
    data = json.loads((tmp_path / screen.SPEAKING_JSON).read_text(encoding="utf-8"))
    assert data["layout"] == screen.GLOW and not data["same_as_main"]


@needs_ffmpeg
def test_話している人の表示が無い録画は使わない(tmp_path):
    video = tmp_path / "slides.mp4"
    _encode(video, [blank(color=(250, 250, 250))] * 30)
    t0 = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    main = _input(video, t0, 3.0)
    assert screen.run(tmp_path, t0, [main], main, engine=fake_ocr, log=lambda m: None) == []
    assert not (tmp_path / screen.SPEAKING_JSON).exists()


def test_OCR_が無ければ読まない(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "find_engine", lambda: None)
    t0 = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    main = _input(tmp_path / "rec.mp4", t0, 3.0)
    messages = []
    assert screen.run(tmp_path, t0, [main], main, log=messages.append) == []
    assert "OCR" in messages[0]


def test_Tesseract_の結果を行にまとめる():
    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t10\t20\t30\t12\t90\t山田\n"
        "5\t1\t1\t1\t1\t2\t45\t21\t30\t12\t90\t太郎\n"
        "5\t1\t2\t1\t1\t1\t10\t80\t40\t12\t90\tほか\n"
    )
    lines = ocr.parse_tsv(tsv)
    assert lines[0] == ocr.Line("山田 太郎", 10, 20, 65, 13)
    assert lines[1].text == "ほか"


def test_濁点と半濁点の読み違いは似た名前より先に寄せる():
    # 生の文字では「ぽんた」と「ぼんこ」が同じくらい似ているが、点の違いだけの「ぽんた」に寄せる
    unified = screen.unify(Counter({"ぼんた": 5}), known=["ぽんた", "ぼんこ"])
    assert unified["ぼんた"] == "ぽんた"
    assert screen.similar("ポンタ", "ぽんた") == pytest.approx(0.99)
