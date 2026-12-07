"""会議ごとのフォルダと、入力の記録（meeting.json）を作る。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from meeting import __version__, media

MANIFEST_NAME = "meeting.json"
MAX_TITLE_LEN = 60

_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}  # fmt: skip


# 録画の名前にある日時。たとえば
# - Meet の録画や Gemini メモ: 「定例 - 2026/10/15 13:59 JST～Recording」（Windows に保存すると / と : は _）
# - OBS: 「2026-10-15 13-59-03」、Xbox Game Bar: 「Discord 2026-10-15 13-59-03」
# - Snipping Tool: 「画面録画 2026-10-15 135903」、NVIDIA: 「Discord 2026.10.15 - 13.59.03.01」
_NAME_TIME = re.compile(
    r"(20\d\d)[/_.\-](\d{1,2})[/_.\-](\d{1,2})[ _T\-]+(\d{1,2})[:_.\-]?(\d{2})"
    r"(?:[:_.\-]?(\d{2}))?"
    r"(?:\s*(JST|GMT|UTC)([+-]\d{1,2})?(?:[:_]?(\d{2}))?)?"
)


def time_in_name(name: str) -> datetime | None:
    """ファイル名にある会議の日時。時間帯が書かれていなければ、この PC の時間帯とみなす。"""
    m = _NAME_TIME.search(name)
    if m is None:
        return None
    year, month, day, hour, minute, second, zone, shift, shift_min = m.groups()
    try:
        naive = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second or 0))
    except ValueError:
        return None
    if zone is None:
        return naive.astimezone()
    if zone == "JST":
        offset = timedelta(hours=9)
    else:
        hours = int(shift or 0)
        minutes = int(shift_min or 0) * (-1 if hours < 0 else 1)
        offset = timedelta(hours=hours, minutes=minutes)
    return naive.replace(tzinfo=timezone(offset))


class InputError(Exception):
    """入力ファイルが使えないときのエラー。"""


@dataclass(frozen=True)
class InputFile:
    path: Path
    kind: str
    size_bytes: int
    modified_at: datetime
    duration_sec: float | None = None
    created_at: datetime | None = None
    # ファイル名（または一緒に渡した Gemini メモの名前）にある会議の日時
    named_at: datetime | None = None

    def estimated_start(self) -> datetime:
        """録音・録画が始まった時刻の見当。

        ファイルに開始時刻があればそれを使う。無ければ名前にある日時を使う（Drive から落とした
        Meet の録画や、OBS などで画面を録画したものには開始時刻が入っていないことがある）。それも無ければ、更新時刻（録り終えた時刻）から長さを引く。
        """
        if self.created_at is not None:
            return self.created_at
        if self.named_at is not None:
            return self.named_at
        if self.duration_sec is not None:
            return self.modified_at - timedelta(seconds=self.duration_sec)
        return self.modified_at


def read_inputs(
    paths: list[Path], probe: Callable[[Path], media.MediaInfo] = media.probe
) -> list[InputFile]:
    if not paths:
        raise InputError("入力ファイルを 1 つ以上指定してください。")
    inputs = []
    for path in paths:
        if not path.is_file():
            raise InputError(f"ファイルが見つかりません: {path}")
        kind = media.kind_of(path)
        if kind is None:
            raise InputError(f"この種類のファイルは扱えません: {path}")
        stat = path.stat()
        info = probe(path) if kind in ("audio", "video") else media.MediaInfo()
        inputs.append(
            InputFile(
                path=path.resolve(),
                kind=kind,
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime).astimezone(),
                duration_sec=info.duration_sec,
                created_at=info.created_at,
                named_at=time_in_name(path.stem),
            )
        )
    recordings = [i for i in inputs if i.kind in ("audio", "video")]
    if not recordings:
        raise InputError("録音か録画のファイルを 1 つ以上指定してください。")
    # 録画の名前を変えていても、一緒に渡した Gemini メモの名前に日時があれば使う（録画が 1 つのとき）
    memo_times = [i.named_at for i in inputs if i.kind == "text" and i.named_at is not None]
    only = recordings[0]
    if len(recordings) == 1 and only.created_at is None and only.named_at is None and memo_times:
        inputs[inputs.index(only)] = replace(only, named_at=min(memo_times))
    return inputs


def estimate_start(inputs: list[InputFile]) -> datetime:
    """会議の開始時刻の見当。録音・録画のうち、いちばん早く始まったもの。"""
    return min(i.estimated_start() for i in inputs if i.kind in ("audio", "video"))


def default_title(inputs: list[InputFile]) -> str:
    stem = next(i for i in inputs if i.kind in ("audio", "video")).path.stem
    m = _NAME_TIME.search(stem)
    # 「定例 - 2026/10/15 13:59 JST～Recording」の日時から後ろは、会議名ではない
    title = stem[: m.start()].rstrip(" -_(（") if m else stem
    return title or stem


def safe_title(title: str) -> str:
    """Windows のフォルダ名に使える形に直す。"""
    t = _INVALID_CHARS.sub("_", title)
    t = re.sub(r"\s+", " ", t).strip()
    t = t[:MAX_TITLE_LEN].rstrip(". ")
    if not t:
        return "会議"
    if t.split(".")[0].upper() in _WINDOWS_RESERVED:
        t = "_" + t
    return t


def create_meeting_dir(output_dir: Path, title: str, started_at: datetime) -> Path:
    """保存先に `YYYY-MM-DD_HHMM_会議名` のフォルダを作る。同じ名前があれば `_2` などを付ける。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    base = f"{started_at:%Y-%m-%d_%H%M}_{safe_title(title)}"
    for n in range(1, 1000):
        name = base if n == 1 else f"{base}_{n}"
        candidate = output_dir / name
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise InputError(f"同じ名前のフォルダが多すぎて作れません: {output_dir / base}")


def meeting_key(meeting_dir: Path) -> str:
    """同じ会議を処理し直しても変わらない名前。フォルダ名から、重なったときの `_2` などを除いたもの。"""
    try:
        data = json.loads((meeting_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        started_at = datetime.fromisoformat(data["started_at"])
        return f"{started_at:%Y-%m-%d_%H%M}_{safe_title(data['title'])}"
    except (OSError, KeyError, TypeError, ValueError):
        return meeting_dir.name


def same_meeting(name: str, key: str) -> bool:
    """name が key の会議（`key` か、処理し直してできた `key_2` など）か。"""
    return name == key or re.fullmatch(re.escape(key) + r"_\d+", name) is not None


def write_manifest(
    meeting_dir: Path,
    title: str,
    started_at: datetime,
    inputs: list[InputFile],
    mic: InputFile | None = None,
) -> Path:
    data = {
        "schema": 1,
        "app_version": __version__,
        "title": title,
        "started_at": started_at.isoformat(timespec="seconds"),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "inputs": [
            {
                "path": str(i.path),
                "kind": i.kind,
                "size_bytes": i.size_bytes,
                "duration_sec": i.duration_sec,
                "recorded_at": i.created_at.isoformat(timespec="seconds") if i.created_at else None,
                "modified_at": i.modified_at.isoformat(timespec="seconds"),
            }
            for i in inputs
        ],
        # 本人のマイクだけを別に録ったファイル
        "mic": str(mic.path) if mic else None,
    }
    path = meeting_dir / MANIFEST_NAME
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
