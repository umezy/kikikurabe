import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from meeting import media, meeting

JST = timezone(timedelta(hours=9))


def _touch(path: Path, mtime: datetime, data: bytes = b"x") -> Path:
    path.write_bytes(data)
    ts = mtime.timestamp()
    os.utime(path, (ts, ts))
    return path


def _no_probe(path: Path) -> media.MediaInfo:
    return media.MediaInfo()


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("定例会議", "定例会議"),
        ('a<b>c:d"e/f\\g|h?i*j', "a_b_c_d_e_f_g_h_i_j"),
        ("  前後の  空白  ", "前後の 空白"),
        ("末尾の点.", "末尾の点"),
        ("", "会議"),
        ("...", "会議"),
        ("CON", "_CON"),
        ("com1.txt", "_com1.txt"),
        ("CONTROL", "CONTROL"),
        ("あ" * 100, "あ" * meeting.MAX_TITLE_LEN),
    ],
)
def test_フォルダ名に使える会議名にする(title, expected):
    assert meeting.safe_title(title) == expected


def test_開始時刻はファイルの記録を優先する():
    created = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    f = meeting.InputFile(
        path=Path("a.m4a"),
        kind="audio",
        size_bytes=1,
        modified_at=datetime(2026, 10, 15, 17, 0, tzinfo=JST),
        duration_sec=1800,
        created_at=created,
    )
    assert f.estimated_start() == created


def test_開始時刻の記録が無ければ更新時刻から長さを引く():
    f = meeting.InputFile(
        path=Path("a.m4a"),
        kind="audio",
        size_bytes=1,
        modified_at=datetime(2026, 10, 15, 17, 0, tzinfo=JST),
        duration_sec=1800,
    )
    assert f.estimated_start() == datetime(2026, 10, 15, 16, 30, tzinfo=JST)


def test_長さも分からなければ更新時刻を使う():
    modified = datetime(2026, 10, 15, 17, 0, tzinfo=JST)
    f = meeting.InputFile(path=Path("a.m4a"), kind="audio", size_bytes=1, modified_at=modified)
    assert f.estimated_start() == modified


def test_入力を読む(tmp_path):
    mtime = datetime(2026, 10, 15, 17, 0, tzinfo=JST)
    audio = _touch(tmp_path / "録音.m4a", mtime, b"abc")
    memo = _touch(tmp_path / "メモ.txt", mtime)
    probed = []

    def probe(path):
        probed.append(path)
        return media.MediaInfo(duration_sec=60.0)

    inputs = meeting.read_inputs([audio, memo], probe=probe)

    assert [i.kind for i in inputs] == ["audio", "text"]
    assert inputs[0].size_bytes == 3
    assert inputs[0].duration_sec == 60.0
    assert inputs[0].modified_at == mtime
    assert inputs[1].duration_sec is None
    assert probed == [audio]  # 文字の資料は ffprobe にかけない


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # Drive の Meet の録画と Gemini メモ。Windows に保存すると / と : は _ になる
        (
            "キックオフ - 2026_10_15 13_59 JST～Recording",
            datetime(2026, 10, 15, 13, 59, tzinfo=JST),
        ),
        (
            "キックオフ - 2026/10/15 13:59 JST - Gemini によるメモ",
            datetime(2026, 10, 15, 13, 59, tzinfo=JST),
        ),
        ("Weekly (2026-10-15 04:59 GMT+9)", datetime(2026, 10, 15, 4, 59, tzinfo=JST)),
        (
            "Weekly (2026-10-15 13_59 GMT-07_30)",
            datetime(2026, 10, 15, 13, 59, tzinfo=timezone(-timedelta(hours=7, minutes=30))),
        ),
        # 画面の録画（OBS、Xbox Game Bar、Snipping Tool、NVIDIA）
        ("2026-10-15 13-59-03", datetime(2026, 10, 15, 13, 59, 3).astimezone()),
        ("Discord 2026-10-15 13-59-03", datetime(2026, 10, 15, 13, 59, 3).astimezone()),
        ("画面録画 2026-10-15 135903", datetime(2026, 10, 15, 13, 59, 3).astimezone()),
        ("Discord 2026.10.15 - 13.59.03.01", datetime(2026, 10, 15, 13, 59, 3).astimezone()),
        ("recording", None),
        ("2026-10-15 25_00", None),
    ],
)
def test_名前にある会議の日時(name, expected):
    assert meeting.time_in_name(name) == expected


def test_録画に開始時刻が無ければ名前の日時を使う(tmp_path):
    downloaded = datetime(2026, 10, 18, 22, 52, tzinfo=JST)
    video = _touch(tmp_path / "キックオフ - 2026_10_15 13_59 JST～Recording.mp4", downloaded)

    inputs = meeting.read_inputs([video], probe=lambda p: media.MediaInfo(duration_sec=1985.0))

    started = datetime(2026, 10, 15, 13, 59, tzinfo=JST)
    assert meeting.estimate_start(inputs) == started
    assert meeting.default_title(inputs) == "キックオフ"


def test_録画の名前を変えていれば_Gemini_メモの名前の日時を使う(tmp_path):
    downloaded = datetime(2026, 10, 18, 22, 52, tzinfo=JST)
    video = _touch(tmp_path / "recording.mp4", downloaded)
    memo = _touch(
        tmp_path / "キックオフ - 2026_10_15 13_59 JST - Gemini によるメモ.txt", downloaded
    )

    inputs = meeting.read_inputs(
        [video, memo], probe=lambda p: media.MediaInfo(duration_sec=1985.0)
    )

    assert inputs[0].estimated_start() == datetime(2026, 10, 15, 13, 59, tzinfo=JST)
    assert meeting.estimate_start(inputs) == datetime(2026, 10, 15, 13, 59, tzinfo=JST)
    assert meeting.default_title(inputs) == "recording"


def test_録音が無ければエラー(tmp_path):
    memo = _touch(tmp_path / "メモ.txt", datetime.now())
    with pytest.raises(meeting.InputError, match="録音か録画"):
        meeting.read_inputs([memo], probe=_no_probe)


def test_無いファイルはエラー(tmp_path):
    with pytest.raises(meeting.InputError, match="見つかりません"):
        meeting.read_inputs([tmp_path / "無い.m4a"], probe=_no_probe)


def test_扱えない種類はエラー(tmp_path):
    doc = _touch(tmp_path / "資料.docx", datetime.now())
    with pytest.raises(meeting.InputError, match="扱えません"):
        meeting.read_inputs([doc], probe=_no_probe)


def test_入力が空ならエラー():
    with pytest.raises(meeting.InputError):
        meeting.read_inputs([], probe=_no_probe)


def test_会議の開始はいちばん早い録音にする(tmp_path):
    early = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    late = datetime(2026, 10, 15, 16, 5, tzinfo=JST)
    memo_time = datetime(2026, 10, 15, 9, 0, tzinfo=JST)
    inputs = [
        meeting.InputFile(Path("画面.mp4"), "video", 1, late),
        meeting.InputFile(Path("メモ.txt"), "text", 1, memo_time),
        meeting.InputFile(Path("録音.m4a"), "audio", 1, early),
    ]
    assert meeting.estimate_start(inputs) == early
    assert meeting.default_title(inputs) == "画面"


def test_同じ名前のフォルダがあれば番号を付ける(tmp_path):
    started = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    first = meeting.create_meeting_dir(tmp_path / "out", "定例", started)
    second = meeting.create_meeting_dir(tmp_path / "out", "定例", started)

    assert first.name == "2026-10-15_1600_定例"
    assert second.name == "2026-10-15_1600_定例_2"
    assert first.is_dir() and second.is_dir()


def test_記録ファイルを書く(tmp_path):
    started = datetime(2026, 10, 15, 16, 0, tzinfo=JST)
    recorded = datetime(2026, 10, 15, 16, 0, 30, tzinfo=JST)
    inputs = [
        meeting.InputFile(
            path=tmp_path / "録音.m4a",
            kind="audio",
            size_bytes=10,
            modified_at=datetime(2026, 10, 15, 17, 0, tzinfo=JST),
            duration_sec=3600.5,
            created_at=recorded,
        )
    ]
    path = meeting.write_manifest(tmp_path, "定例", started, inputs)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "meeting.json"
    assert "定例" in path.read_text(encoding="utf-8")  # 日本語はエスケープしない
    assert data["schema"] == 1
    assert data["title"] == "定例"
    assert data["started_at"] == "2026-10-15T16:00:00+09:00"
    assert data["inputs"] == [
        {
            "path": str(tmp_path / "録音.m4a"),
            "kind": "audio",
            "size_bytes": 10,
            "duration_sec": 3600.5,
            "recorded_at": "2026-10-15T16:00:30+09:00",
            "modified_at": "2026-10-15T17:00:00+09:00",
        }
    ]
