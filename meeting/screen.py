"""録画の画面から「いま話している人」の名前を読み取り、時刻つきで残す（speaking.json）。

会議のアプリは、話している人を画面で示す。録画の映像からそれを読む。
- Meet の録画（Drive に保存されるもの）: 話している人が画面いっぱいに映り、左下に名前が出る。
  画面共有の間は、右側の枠に話している人が映り、その枠の左下に名前が出る。
- Meet や Discord の画面を録画したもの: 話している人の枠やアイコンが色の付いた縁で光る
  （Discord は緑、Meet は青）。名前は枠の中の左下か、アイコンの右（または下）に出る。
名前は OCR で読む。画像はファイルに書かず、PC の外にも出さない。

発言との突き合わせ（画面の表示の遅れの推定、発言ごとの名前）もここで行う。
10/15 と 10/6 の Meet の録画では、Gemini の文字起こしで誰の発言か分かった発言のうち、
画面の名前と合う文字は 99% ほど、画面だけで名前を付けても Gemini と合う文字は 97% ほどだった。
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from meeting import materials, ocr
from meeting.meeting import InputFile
from meeting.text import name_similarity as similar
from meeting.text import normalize
from meeting.transcript import SELF_SPEAKER, UNKNOWN_SPEAKER

SPEAKING_JSON = "speaking.json"
# 1 秒あたりに調べる画面の数
FPS = 2
# これより大きな録画は縮めて読む（名前の文字が読める大きさ）
MAX_WIDTH = 1920

# 見た目の種類
RECORDING = "meet-recording"
GLOW = "glow"
LAYOUT_NAMES = {RECORDING: "Meet の録画", GLOW: "話している人の縁が光る画面"}

# --- Meet の録画の、名前が出る場所（画面の幅・高さに対する割合: 左, 右, 上, 下） ---
RECORDING_LABEL = (0.0, 0.5, 0.935, 0.995)
# 名前の行の左端はここより左にある。映像の中の文字と見分ける
RECORDING_LABEL_LEFT = 0.04
# 画面共有の間に、話している人が映る右側の枠と、その左下の名前
SIDE_TILE = (0.751, 1.0, 0.375, 0.625)
SIDE_LABEL = (0.751, 1.0, 0.57, 0.63)
SIDE_LABEL_LEFT = 0.775


@dataclass(frozen=True)
class Glow:
    """話している人を示す縁の色。色相は度、彩度と明るさは 0〜1。"""

    name: str
    hue: tuple[float, float]
    min_s: float
    min_v: float


GLOWS = (
    Glow("緑（Discord）", (115.0, 170.0), 0.4, 0.4),
    Glow("青（Meet）", (195.0, 235.0), 0.3, 0.55),
)
# 縁を探すときの縮小の倍率（1920 幅なら 480 幅のます目で探す）
GLOW_CELL = 4
# 縁とみなす最小の大きさ（ます目の数）
GLOW_MIN_CELLS = 6
# 縁の内側（四方から 25% 入った所）にある、同じ色の割合の上限。塗りつぶしのボタンなどを除く
GLOW_MAX_INNER = 0.05
# 縁の線が、外枠の長さに対してどれだけあるか
GLOW_MIN_OUTLINE = 0.4
# この大きさ（画面に対する割合）以上なら映像の枠、より小さければアイコン
TILE_MIN = 0.08
# 同じ枠の名前を、続けて光っている間に読み直す間隔（秒）
GLOW_REREAD_SEC = 5.0

# 自分の枠に出る名前
SELF_NAMES = {"あなた", "you", "自分"}
_SELF_SUFFIX = re.compile(r"[(（](あなた|you|自分)[)）]$", re.IGNORECASE)
_CLOCK = re.compile(r"\d{1,2}[:：]\d{2}")
_EDGE_JUNK = " |｜—–―=_~・.,:;'`"

# 名前の表記ゆれをまとめるときの、似ている度合い（0〜1）。
# 読めた回数が少ない表記（OCR の読み違い）は、いちばん多い表記の 2 割以下なら、もっと緩くまとめる
SAME_NAME = 0.8
RARE_SAME_NAME = 0.6
RARE_SHARE = 0.2
# 渡された名前（Gemini の表示名や保存済みの声の名前）に寄せるときの、似ている度合い。
# 3 字の名前の 1 字を読み違えると 0.67 になる。2 番目に似た名前とこれだけ差がなければ寄せない
KNOWN_NAME = 0.6
KNOWN_MARGIN = 0.15
# 同じ人が光っている区間の、途切れをつなぐ長さ（秒）
BRIDGE_SEC = 1.0

# 発言 1 つに名前を付けるのに要る、いちばん長く出ていた名前の割合
UTTERANCE_MIN_SHARE = 0.5
# 話者ごとの名前に自信ありとする、割合と秒数
SPEAKER_MIN_SHARE = 0.6
SPEAKER_MIN_SEC = 5.0
# 画面の表示は話し始めより少し遅れる。推定できないときの値（10/15 と 10/6 の Meet の録画で 0.5 秒）
DEFAULT_LAG = 0.5
# 遅れを探す幅（秒）。録画が録音と同じファイルなら狭く、別のファイルなら開始時刻の誤差を見込んで広く
LAG_RANGE_SAME = 3.0
LAG_RANGE_OTHER = 60.0


class ScreenError(Exception):
    """録画を読めないときのエラー。"""


@dataclass(frozen=True)
class Turn:
    """画面で、この人が話していると示されていた区間（会議の時刻）。"""

    start: float
    end: float
    name: str


# --- 映像を読む ---


def frame_size(path: Path, max_width: int = MAX_WIDTH) -> tuple[int, int] | None:
    """読むときの映像の大きさ。映像が無ければ None。"""
    try:
        size = materials.video_size(path)
    except materials.MaterialsError as e:
        raise ScreenError(str(e)) from e
    if size is None:
        return None
    w, h = size
    if w > max_width:
        w, h = max_width, round(h * max_width / w)
    return w - w % 2, h - h % 2


def frames(
    path: Path, size: tuple[int, int], fps: float = FPS
) -> Iterator[tuple[float, np.ndarray]]:
    """(録画の始まりからの秒, RGB の画面) を順に返す。"""
    w, h = size
    cmd = [materials._ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-an",
           "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=w * h * 3)
    n = w * h * 3
    i = 0
    try:
        while True:
            data = proc.stdout.read(n)
            if len(data) < n:
                break
            yield i / fps, np.frombuffer(data, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        proc.stdout.close()
        err = proc.stderr.read()
        proc.stderr.close()
        code = proc.wait()
    if code != 0 and i == 0:
        raise ScreenError(err.decode("utf-8", errors="replace").strip())


def frame_at(path: Path, sec: float, size: tuple[int, int]) -> np.ndarray | None:
    w, h = size
    cmd = [materials._ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{sec:.3f}", "-i", str(path),
           "-frames:v", "1", "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]  # fmt: skip
    data = subprocess.run(cmd, capture_output=True).stdout
    if len(data) < w * h * 3:
        return None
    return np.frombuffer(data[: w * h * 3], np.uint8).reshape(h, w, 3)


def _region(frame: np.ndarray, box) -> tuple[np.ndarray, int, int]:
    """割合で表した範囲の画像と、その左上の位置。"""
    h, w = frame.shape[:2]
    x0, x1, y0, y1 = box
    left, top = int(x0 * w), int(y0 * h)
    return frame[top : int(y1 * h), left : int(x1 * w)], left, top


def read_lines(
    engine: ocr.Engine, image: np.ndarray, left: int = 0, top: int = 0, frame_h: int = 1080
) -> list[ocr.Line]:
    """画像の文字を読み、位置を元の画面に直す。画面が OCR の読みやすい高さより低ければ広げて渡す。"""
    if image.size == 0:
        return []
    k = max(1, round(ocr.preferred_height(engine) / frame_h))
    if k > 1:
        image = image.repeat(k, axis=0).repeat(k, axis=1)
    return [
        ocr.Line(line.text, left + line.x / k, top + line.y / k, line.w / k, line.h / k)
        for line in engine(np.ascontiguousarray(image))
    ]


# --- 名前の文字 ---


def clean(text: str) -> str:
    """OCR で読んだ名前を整える。名前らしくなければ空にする。"""
    name = materials.tidy(text).replace("\n", " ").strip(_EDGE_JUNK)
    letters = [c for c in normalize(name) if c.isalpha()]
    if len(normalize(name)) < 2 or not letters or _CLOCK.search(name):
        return ""
    return name


def is_self(name: str) -> bool:
    """自分の枠の名前（Meet では「あなた」と出る）。"""
    n = normalize(name).lower()
    return n in SELF_NAMES or bool(_SELF_SUFFIX.search(name.strip()))


def unify(counts: Counter, known: list[str] = ()) -> dict[str, str]:
    """読んだ表記 → まとめた名前。似た表記は、いちばん多く読めた表記か、渡された名前にそろえる。"""
    result: dict[str, str] = {}
    heads: list[str] = []
    for text, count in counts.most_common():
        if is_self(text):
            result[text] = SELF_SPEAKER
            continue
        head = next(
            (
                h
                for h in heads
                if similar(text, h) >= SAME_NAME
                or (similar(text, h) >= RARE_SAME_NAME and count <= RARE_SHARE * counts[h])
            ),
            None,
        )
        if head is None:
            heads.append(text)
            head = text
        result[text] = head
    known = list(dict.fromkeys(known))
    for head in heads:
        ranked = sorted(((similar(head, k), k) for k in known), reverse=True)
        if not ranked or ranked[0][0] < KNOWN_NAME:
            continue
        if len(ranked) > 1 and ranked[1][0] > ranked[0][0] - KNOWN_MARGIN:
            continue  # どちらの人か決められない
        for text, h in result.items():
            if h == head:
                result[text] = ranked[0][1]
    return result


# --- Meet の録画 ---


def side_tile(frame: np.ndarray) -> bool:
    """画面共有の間の見た目（右側に話している人の枠がある）か。

    枠の上下は黒く、枠の中は少し明るい一様な灰色になっている。
    """
    x0, x1, y0, y1 = SIDE_TILE
    above, _, _ = _region(frame, (x0 + 0.01, x1 - 0.01, y0 - 0.02, y0 - 0.005))
    below, _, _ = _region(frame, (x0 + 0.01, x1 - 0.01, y1 + 0.005, y1 + 0.02))
    band, _, _ = _region(frame, (x0 + 0.01, x1 - 0.01, y0 + 0.005, y0 + 0.025))
    if above.size == 0 or below.size == 0 or band.size == 0:
        return False
    band = band.astype(np.float32)
    return (
        float(above.mean()) < 4 and float(below.mean()) < 4 and band.mean() > 8 and band.std() < 6
    )


class RecordingReader:
    """Meet の録画の、話している人の名前を読む。同じ見た目の名前は 1 度だけ OCR にかける。"""

    def __init__(self, engine: ocr.Engine):
        self.engine = engine
        self.cache: dict[str, str] = {}

    def __call__(self, frame: np.ndarray) -> tuple[str, ...]:
        w = frame.shape[1]
        side = bool(side_tile(frame))
        box, max_left = (
            (SIDE_LABEL, SIDE_LABEL_LEFT) if side else (RECORDING_LABEL, RECORDING_LABEL_LEFT)
        )
        image, left, top = _region(frame, box)
        if image.size == 0:
            return ()
        key = hashlib.md5(
            bytes([side]) + np.packbits(image.min(axis=2) > 150).tobytes()
        ).hexdigest()
        if key not in self.cache:
            lines = [
                line
                for line in read_lines(self.engine, image, left, top, frame.shape[0])
                if line.x < max_left * w and clean(line.text)
            ]
            # 名前の行は 1 行。いくつか読めたら、いちばん下のもの
            best = max(lines, key=lambda line: line.bottom, default=None)
            self.cache[key] = clean(best.text) if best else ""
        name = self.cache[key]
        return (name,) if name else ()


# --- 縁が光る画面（Meet や Discord の画面の録画） ---


def glow_cells(frame: np.ndarray, glow: Glow) -> np.ndarray:
    """縁の色の画素があるます目（GLOW_CELL 画素四方ごと）。"""
    h, w = frame.shape[:2]
    small = frame[: h - h % GLOW_CELL : 2, : w - w % GLOW_CELL : 2].astype(np.int16)
    mx = small.max(axis=2)
    mn = small.min(axis=2)
    d = mx - mn
    cand = (mx >= glow.min_v * 255) & (d >= glow.min_s * np.maximum(mx, 1))
    mask = np.zeros(mx.shape, bool)
    ys, xs = np.nonzero(cand)
    if len(ys):
        r, g, b = (small[ys, xs, k].astype(np.float32) for k in range(3))
        m, dd = mx[ys, xs].astype(np.float32), d[ys, xs].astype(np.float32)
        hue = (
            np.where(
                m == r, ((g - b) / dd) % 6, np.where(m == g, (b - r) / dd + 2, (r - g) / dd + 4)
            )
            * 60
        )
        lo, hi = glow.hue
        mask[ys, xs] = (hue >= lo) & (hue <= hi)
    k = GLOW_CELL // 2
    hh, ww = mask.shape[0] // k, mask.shape[1] // k
    return mask[: hh * k, : ww * k].reshape(hh, k, ww, k).any(axis=(1, 3))


def components(mask: np.ndarray) -> list[list[tuple[int, int, int]]]:
    """つながった画素のまとまり。それぞれ (行, 始まりの列, 終わりの列の次) の並び。"""
    runs: list[tuple[int, int, int]] = []
    row_runs: list[list[int]] = []
    for y in range(mask.shape[0]):
        row = mask[y]
        ids = []
        if row.any():
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0], strict=True):
                ids.append(len(runs))
                runs.append((y, int(s), int(e)))
        row_runs.append(ids)
    parent = list(range(len(runs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y in range(1, len(row_runs)):
        for i in row_runs[y]:
            _, s, e = runs[i]
            for j in row_runs[y - 1]:
                _, s2, e2 = runs[j]
                if s <= e2 and s2 <= e:  # 斜めも含めてつながっている
                    parent[find(i)] = find(j)
    groups: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for i, run in enumerate(runs):
        groups[find(i)].append(run)
    return list(groups.values())


def outline_box(group: list[tuple[int, int, int]]) -> tuple[int, int, int, int] | None:
    """枠やアイコンの縁らしいまとまりなら、その外枠 (左, 上, 右, 下)。塗りつぶしは除く。"""
    x0 = min(s for _, s, _ in group)
    x1 = max(e for _, _, e in group)
    y0 = min(y for y, _, _ in group)
    y1 = max(y for y, _, _ in group) + 1
    w, h = x1 - x0, y1 - y0
    if w < GLOW_MIN_CELLS or h < GLOW_MIN_CELLS:
        return None
    count = sum(e - s for _, s, e in group)
    if count < GLOW_MIN_OUTLINE * 2 * (w + h):
        return None
    ix0, ix1 = x0 + w / 4, x1 - w / 4
    iy0, iy1 = y0 + h / 4, y1 - h / 4
    inner = sum(max(0.0, min(e, ix1) - max(s, ix0)) for y, s, e in group if iy0 <= y + 0.5 <= iy1)
    if inner > GLOW_MAX_INNER * (ix1 - ix0) * (iy1 - iy0):
        return None
    return x0, y0, x1, y1


def glow_boxes(frame: np.ndarray, glow: Glow) -> list[tuple[int, int, int, int]]:
    """光っている縁の外枠（画面の画素）。"""
    boxes = []
    for group in components(glow_cells(frame, glow)):
        box = outline_box(group)
        if box is not None:
            boxes.append(tuple(v * GLOW_CELL for v in box))
    return boxes


def name_near(frame: np.ndarray, box, engine: ocr.Engine) -> str:
    """光っている縁の近くに出ている名前。映像の枠なら中の左下、アイコンなら右か下。"""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw >= TILE_MIN * w and bh >= TILE_MIN * h:
        left, top = x0, int(y0 + 0.55 * bh)
        image = frame[top:y1, x0 : int(x0 + 0.85 * bw)]
        lines = [line for line in read_lines(engine, image, left, top, h) if clean(line.text)]
        # 枠の左下の角にいちばん近い行
        best = min(lines, key=lambda line: (line.x - x0) + (y1 - line.bottom), default=None)
        return clean(best.text) if best else ""
    left, top = max(0, int(x0 - 3 * bw)), max(0, int(y0 - 0.5 * bh))
    image = frame[top : min(h, int(y1 + 2.5 * bh)), left : min(w, int(x1 + 12 * bw))]
    lines = [line for line in read_lines(engine, image, left, top, h) if clean(line.text)]
    cy = (y0 + y1) / 2
    beside = [line for line in lines if line.x >= x1 - 0.2 * bw and line.y <= cy <= line.bottom]
    if beside:
        return clean(min(beside, key=lambda line: line.x).text)
    below = [line for line in lines if line.y >= y1 - 0.2 * bh]
    cx = (x0 + x1) / 2
    best = min(below, key=lambda line: abs(line.x + line.w / 2 - cx) + (line.y - y1), default=None)
    return clean(best.text) if best else ""


class GlowReader:
    """縁が光っている人の名前を読む。同じ所が光り続けている間は、ときどき読み直すだけにする。"""

    def __init__(self, engine: ocr.Engine, glows=GLOWS):
        self.engine = engine
        self.glows = glows
        # 光っている所 → (最後に読んだ秒, 名前)
        self.lit: dict[tuple, tuple[float, str]] = {}

    def boxes(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        return [box for glow in self.glows for box in glow_boxes(frame, glow)]

    def __call__(self, frame: np.ndarray, t: float = 0.0) -> tuple[str, ...]:
        h, w = frame.shape[:2]
        lit = {}
        names = []
        for box in self.boxes(frame):
            # 少しの揺れは同じ所とみなす
            key = tuple(round(v / (w / 60)) for v in box)
            last = self.lit.get(key)
            if last is not None and t - last[0] < GLOW_REREAD_SEC and last[1]:
                lit[key] = last
            else:
                lit[key] = (t, name_near(frame, box, self.engine))
            if lit[key][1]:
                names.append(lit[key][1])
        self.lit = lit
        return tuple(dict.fromkeys(names))


# --- 見た目の判定と読み取り ---


def detect_layout(
    path: Path, size: tuple[int, int], duration: float, engine: ocr.Engine, samples: int = 24
) -> str | None:
    """録画の見た目。録画の中から何枚か取り出して調べる。どちらでもなければ None。"""
    glow = GlowReader(engine)
    recording = RecordingReader(engine)
    lit = 0
    labels: Counter = Counter()
    seen = 0
    for k in range(samples):
        frame = frame_at(path, duration * (k + 0.5) / samples, size)
        if frame is None:
            continue
        seen += 1
        if glow(frame, t=k * 1000.0):
            lit += 1
        labels.update(recording(frame))
    if seen == 0:
        return None
    if lit >= max(2, 0.1 * seen):
        return GLOW
    # Meet の録画なら、ほとんどの画面で左下に名前があり、話す人が替わると名前も替わる
    if sum(labels.values()) >= 0.6 * seen and len(labels) >= 2:
        return RECORDING
    return None


def read(
    path: Path,
    engine: ocr.Engine,
    layout: str | None = None,
    known: list[str] = (),
    duration: float | None = None,
    log=lambda message: print(message, file=sys.stderr),
) -> tuple[str | None, list[Turn]]:
    """録画の画面から、話している人の区間を読む。時刻は録画の始まりからの秒。"""
    size = frame_size(path)
    if size is None:
        return None, []
    if layout is None:
        if not duration:
            return None, []
        layout = detect_layout(path, size, duration, engine)
        if layout is None:
            log(f"録画の画面に、話している人の表示が見つかりませんでした: {path.name}")
            return None, []
    log(f"録画の画面から話している人を読んでいます（{LAYOUT_NAMES[layout]}）: {path.name}")
    reader = RecordingReader(engine) if layout == RECORDING else GlowReader(engine)
    samples: list[tuple[str, ...]] = []
    for t, frame in frames(path, size):
        samples.append(reader(frame) if layout == RECORDING else reader(frame, t))
    return layout, to_turns(samples, FPS, known)


def to_turns(samples: list[tuple[str, ...]], fps: float, known: list[str] = ()) -> list[Turn]:
    """画面ごとの名前を、人ごとの区間にする。表記ゆれをそろえ、短い途切れはつなぐ。"""
    counts = Counter(name for names in samples for name in names)
    names_of = unify(counts, known)
    open_: dict[str, list[float]] = {}
    turns: list[Turn] = []
    step = 1 / fps
    for i, names in enumerate(samples):
        t = i * step
        for name in {names_of[n] for n in names}:
            span = open_.get(name)
            if span is not None and t - span[1] <= BRIDGE_SEC + 1e-9:
                span[1] = t + step
            else:
                if span is not None:
                    turns.append(Turn(span[0], span[1], name))
                open_[name] = [t, t + step]
    turns += [Turn(s, e, name) for name, (s, e) in open_.items()]
    return sorted(turns, key=lambda turn: (turn.start, turn.name))


# --- 発言との突き合わせ ---


def _coverage(turns: list[Turn], start: float, end: float) -> dict[str, float]:
    """start〜end のうち、それぞれの名前が出ていた秒数。"""
    cover: dict[str, float] = defaultdict(float)
    for turn in turns:
        overlap = min(end, turn.end) - max(start, turn.start)
        if overlap > 0:
            cover[turn.name] += overlap
    return cover


def utterance_names(utterances, turns: list[Turn], lag: float) -> dict[int, str]:
    """発言ごとに、その間いちばん長く画面に出ていた名前。ほかの人も同じくらい出ていれば付けない。"""
    result = {}
    for i, u in enumerate(utterances):
        start, end = u.start + lag, max(u.end, u.start + 0.2) + lag
        cover = _coverage(turns, start, end)
        if not cover:
            continue
        ranked = sorted(cover.items(), key=lambda kv: -kv[1])
        name, sec = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if sec >= UTTERANCE_MIN_SHARE * (end - start) and second < 0.6 * sec:
            result[i] = name
    return result


def speaker_votes(utterances, turns: list[Turn], lag: float) -> dict[str, dict[str, float]]:
    """声で分けた話者ごとに、話している間に画面に出ていた名前と、その秒数。"""
    votes: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for u in utterances:
        if u.speaker in (SELF_SPEAKER, UNKNOWN_SPEAKER):
            continue
        for name, sec in _coverage(turns, u.start + lag, u.end + lag).items():
            votes[u.speaker][name] += sec
    return {sp: dict(v) for sp, v in votes.items()}


def best_names(votes: dict[str, dict[str, float]]) -> dict[str, tuple[str, float, bool]]:
    """話者ごとの (いちばん長く出ていた名前, その割合, 自信ありか)。"""
    result = {}
    for speaker, names in votes.items():
        total = sum(names.values())
        if total <= 0:
            continue
        name, sec = max(names.items(), key=lambda kv: kv[1])
        share = sec / total
        result[speaker] = (name, share, share >= SPEAKER_MIN_SHARE and sec >= SPEAKER_MIN_SEC)
    return result


def estimate_lag(utterances, turns: list[Turn], span: float = LAG_RANGE_SAME) -> float:
    """画面の表示が、声よりどれだけ遅れているか（秒）。

    ずらし方を変えながら、声で分けた話者ごとに画面の名前がどれだけそろうかを比べ、いちばんそろうものを選ぶ。
    10/15 と 10/6 の Meet の録画では、どちらも 0.5 秒でいちばんそろった。
    """
    speakers: dict[str, int] = {}
    names: dict[str, int] = {}
    mids, who, weight = [], [], []
    for u in utterances:
        if u.speaker in (SELF_SPEAKER, UNKNOWN_SPEAKER):
            continue
        pieces = u.words or [u]
        for p in pieces:
            mids.append((p.start + p.end) / 2)
            who.append(speakers.setdefault(u.speaker, len(speakers)))
            weight.append(max(p.end - p.start, 0.05))
    if not mids or not turns:
        return DEFAULT_LAG
    step = 0.25
    end = max(turn.end for turn in turns)
    slots = np.full(int(end / step) + 2, -1, np.int32)
    for turn in turns:
        idx = names.setdefault(turn.name, len(names))
        a, b = int(turn.start / step), int(turn.end / step)
        region = slots[a:b]
        # 2 人が同時に出ている所は、どちらとも決めない
        region[(region >= 0) & (region != idx)] = -2
        region[region == -1] = idx
    mids_a = np.array(mids)
    who_a = np.array(who)
    weight_a = np.array(weight)

    def purity(lag: float) -> tuple[float, float]:
        k = ((mids_a + lag) / step).astype(int)
        ok = (k >= 0) & (k < len(slots))
        k = np.where(ok, k, 0)
        name = np.where(ok, slots[k], -1)
        keep = name >= 0
        if not keep.any():
            return 0.0, 0.0
        table = np.zeros((len(speakers), len(names)))
        np.add.at(table, (who_a[keep], name[keep]), weight_a[keep])
        total = table.sum()
        return float(table.max(axis=1).sum() / total), float(total)

    def best(candidates) -> float:
        """いちばんそろうずらし方。同じくらいそろうものが続くときは、その真ん中。"""
        scores = [purity(c)[0] for c in candidates]
        top = max(scores)
        good = [c for c, sc in zip(candidates, scores, strict=True) if sc >= top - 0.002]
        return float(good[len(good) // 2])

    if span > LAG_RANGE_SAME:
        coarse = best(np.arange(-span, span + 1e-9, 1.0))
        candidates = np.arange(coarse - 1.0, coarse + 1.0 + 1e-9, step)
    else:
        candidates = np.arange(-span, span + 1e-9, step)
    return round(float(best(candidates)), 2)


# --- 会議フォルダ ---


def save(
    meeting_dir: Path,
    source: Path,
    layout: str,
    offset: float,
    turns: list[Turn],
    same_as_main: bool = True,
) -> Path:
    data = {
        "schema": 1,
        "source": str(source),
        "layout": layout,
        # 録画の時刻に足すと会議の時刻になる秒数（turns は会議の時刻にしてある）
        "offset_sec": round(offset, 2),
        # 文字起こしした録音と同じファイルか。違えば、時刻のずれを広く探す
        "same_as_main": same_as_main,
        "turns": [asdict(t) for t in turns],
    }
    path = meeting_dir / SPEAKING_JSON
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def load(meeting_dir: Path) -> tuple[list[Turn], bool]:
    """(区間, 録画が文字起こしした録音と同じファイルか)。無ければ空。"""
    path = meeting_dir / SPEAKING_JSON
    if not path.exists():
        return [], True
    data = json.loads(path.read_text(encoding="utf-8"))
    turns = [Turn(t["start"], t["end"], t["name"]) for t in data.get("turns", [])]
    return turns, bool(data.get("same_as_main", True))


def run(
    meeting_dir: Path,
    started_at: datetime,
    inputs: list[InputFile],
    main: InputFile,
    known: list[str] = (),
    engine: ocr.Engine | None = None,
    log=lambda message: print(message, file=sys.stderr),
) -> list[Turn]:
    """録画の画面から話している人を読み、speaking.json に残す。録画が無いか、読めなければ空。"""
    videos = [i for i in inputs if i.kind == "video"]
    # 文字起こしした録画を先に調べる（時刻がずれない）
    videos.sort(key=lambda i: i.path != main.path)
    if not videos:
        return []
    engine = engine or ocr.find_engine()
    if engine is None:
        log(
            "OCR が使えないので、録画の画面から話している人は読みません"
            "（Windows の日本語 OCR を docs/setup.md の手順で入れられます）。"
        )
        return []
    for v in videos:
        layout, turns = read(v.path, engine, known=known, duration=v.duration_sec, log=log)
        if not turns:
            continue
        offset = 0.0 if v.path == main.path else (v.estimated_start() - started_at).total_seconds()
        turns = [Turn(round(t.start + offset, 2), round(t.end + offset, 2), t.name) for t in turns]
        save(meeting_dir, v.path, layout, offset, turns, same_as_main=v.path == main.path)
        people = sorted({t.name for t in turns})
        log(f"画面で話していると示された人: {len(people)} 人")
        return turns
    return []
