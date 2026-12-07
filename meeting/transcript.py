"""録音から、話者つきの発言録（transcript.md と transcript.json）を作る。"""

from __future__ import annotations

import gc
import json
import string
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from meeting import asr, audio, diarize
from meeting.meeting import InputFile

TRANSCRIPT_MD = "transcript.md"
TRANSCRIPT_JSON = "transcript.json"
# 別ファイルで録った自分のマイクの話者名
SELF_SPEAKER = "本人"
# どの話者とも重ならない発言
UNKNOWN_SPEAKER = "話者不明"
# 同じ話者の発言がこれより短い間隔で続いたら、1 つにまとめる
MERGE_GAP_SEC = 1.5


@dataclass(frozen=True)
class Utterance:
    start: float
    end: float
    speaker: str
    text: str
    words: tuple[asr.Word, ...] = ()


def speaker_at(turns: list[diarize.Turn], t: float) -> str | None:
    """時刻 t に話している人。誰も話していなければ、いちばん近い区間の人。"""
    best, best_distance = None, float("inf")
    for turn in turns:
        if turn.start <= t <= turn.end:
            return turn.speaker
        distance = min(abs(turn.start - t), abs(turn.end - t))
        if distance < best_distance:
            best, best_distance = turn.speaker, distance
    return best


def split_by_speaker(segments: list[asr.Segment], turns: list[diarize.Turn]) -> list[Utterance]:
    """文字起こしの区切りを、話者の切り替わりで分ける。単語の時刻が無いモデルは区切りごとに付ける。"""
    result: list[Utterance] = []
    for seg in segments:
        if not seg.words:
            speaker = diarize.assign_speakers([seg], turns)[0] or UNKNOWN_SPEAKER
            result.append(Utterance(seg.start, seg.end, speaker, seg.text))
            continue
        group: list[asr.Word] = []
        current = None
        for word in seg.words:
            speaker = speaker_at(turns, (word.start + word.end) / 2) or UNKNOWN_SPEAKER
            if group and speaker != current:
                result.append(_from_words(current, group))
                group = []
            group.append(word)
            current = speaker
        if group:
            result.append(_from_words(current, group))
    return result


def _from_words(speaker: str, words: list[asr.Word]) -> Utterance:
    text = "".join(w.text for w in words).strip()
    return Utterance(words[0].start, words[-1].end, speaker, text, tuple(words))


def letter_names(utterances: list[Utterance]) -> list[Utterance]:
    """話者を、最初に話した順に 話者A、話者B… と呼び直す。本人と不明はそのまま。"""
    names = {SELF_SPEAKER: SELF_SPEAKER, UNKNOWN_SPEAKER: UNKNOWN_SPEAKER}
    result = []
    for u in sorted(utterances, key=lambda u: u.start):
        if u.speaker not in names:
            names[u.speaker] = f"話者{letter(len(names) - 2)}"
        result.append(Utterance(u.start, u.end, names[u.speaker], u.text, u.words))
    return result


def letter(i: int) -> str:
    """0 → A、25 → Z、26 → AA。"""
    letters = string.ascii_uppercase
    if i < len(letters):
        return letters[i]
    return letters[i // len(letters) - 1] + letters[i % len(letters)]


def merge(utterances: list[Utterance]) -> list[Utterance]:
    """同じ話者の発言が間を置かずに続いたら、1 つにまとめる。"""
    result: list[Utterance] = []
    for group in turn_groups(utterances):
        first, last = utterances[group[0]], utterances[group[-1]]
        result.append(
            Utterance(
                first.start,
                last.end,
                first.speaker,
                "".join(utterances[i].text for i in group),
                tuple(w for i in group for w in utterances[i].words),
            )
        )
    return result


def turn_groups(utterances: list[Utterance]) -> list[list[int]]:
    """merge でまとめる発言の番号の組。transcript.md の 1 つの発言が、どの発言からできているか。"""
    groups: list[list[int]] = []
    end = 0.0
    for i, u in enumerate(utterances):
        if (
            groups
            and utterances[groups[-1][-1]].speaker == u.speaker
            and u.start - end <= MERGE_GAP_SEC
        ):
            groups[-1].append(i)
        else:
            groups.append([i])
        end = u.end
    return groups


def shift(utterances: list[Utterance], offset: float) -> list[Utterance]:
    return [
        Utterance(
            u.start + offset,
            u.end + offset,
            u.speaker,
            u.text,
            tuple(asr.Word(w.start + offset, w.end + offset, w.text) for w in u.words),
        )
        for u in utterances
    ]


def by_time(utterances, sec: float) -> list[list[int]]:
    """発言の番号を、始まりの時刻で sec 秒ごとにまとめる。Claude に会議を区切って頼むときに使う。"""
    groups: dict[int, list[int]] = defaultdict(list)
    for i, u in enumerate(utterances):
        groups[int(u.start // sec)].append(i)
    return [groups[k] for k in sorted(groups)]


def clock(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def render(title: str, started_at: datetime, utterances: list[Utterance]) -> str:
    speakers = list(dict.fromkeys(u.speaker for u in utterances))
    lines = [
        f"# 発言録: {title}",
        "",
        f"- 日時: {started_at:%Y-%m-%d %H:%M} から",
        f"- 話者: {'、'.join(speakers) if speakers else '（なし）'}",
        "",
    ]
    for u in utterances:
        lines.append(f"[{clock(u.start)}] **{u.speaker}**: {u.text}")
        lines.append("")
    return "\n".join(lines)


def _rounded(value):
    """時刻をミリ秒までにして、ファイルを小さくする。"""
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    return value


class _Progress:
    """長い処理の進み具合を、数秒おきに 1 行で出す。"""

    def __init__(self, label: str, total_sec: float, log):
        self.label = label
        self.total_sec = total_sec
        self.log = log
        self.last = 0.0

    def __call__(self, done_sec: float) -> None:
        now = time.monotonic()
        if now - self.last >= 10:
            self.last = now
            self.log(f"  {self.label}: {clock(done_sec)} / {clock(self.total_sec)}")


def _transcribe(engine: asr.Engine, samples, label: str, log) -> list[asr.Segment]:
    return engine.transcribe(samples, _Progress(label, audio.duration_of(samples), log))


def _cross_check(
    names, threads: int, samples, log, hotwords=()
) -> list[tuple[str, list[asr.Segment]]]:
    """突き合わせ用に、ほかのモデルでも文字にする。動かなかったモデルは飛ばす。"""
    found = []
    engines = asr.engines(threads, hotwords)
    for k, name in enumerate(names, 1):
        engine = engines[name]
        log(f"突き合わせ用の文字起こし（{k}/{len(names)}）: {engine.description}")
        try:
            engine.load()
            found.append((name, _transcribe(engine, samples, name, log)))
        except Exception as e:  # 1 つ動かなくても発言録は作れる
            log(f"  {name} は動かなかったので、突き合わせに使いません: {type(e).__name__}: {e}")
        finally:
            engine.unload()
            gc.collect()
    return found


def run(
    meeting_dir: Path,
    title: str,
    started_at: datetime,
    main: InputFile,
    mic: InputFile | None,
    engine_name: str,
    diarizer_name: str,
    threads: int,
    num_speakers: int | None = None,
    cross_check: list[str] | tuple[str, ...] = (),
    hotwords: list[str] | tuple[str, ...] = (),
    log=lambda message: print(message, file=sys.stderr),
) -> list[Utterance]:
    """文字起こしと話者分けをして、transcript.md と transcript.json を会議フォルダに書く。

    mic があれば、そちらは本人の声として扱い、main は相手の声として話者を分ける。
    cross_check のモデルでも main を文字にして、議事録を作るときの突き合わせ用に transcript.json に残す。
    hotwords（聞き取ってほしい人名・用語）は、仕組みのあるモデルにだけ渡す。
    """
    engine = asr.engines(threads, hotwords)[engine_name]
    diarizer = diarize.diarizers(threads)[diarizer_name]
    log(f"文字起こしのモデルを読み込んでいます: {engine.description}")
    engine.load()

    log(f"音声を読み込んでいます: {main.path.name}")
    samples = audio.load(main.path)
    log("文字起こしをしています")
    segments = _transcribe(engine, samples, "文字起こし", log)
    mic_segments = None
    if mic is not None:
        log(f"本人のマイクを読み込んでいます: {mic.path.name}")
        mic_samples = audio.load(mic.path)
        mic_segments = _transcribe(engine, mic_samples, "本人のマイク", log)
        del mic_samples
    # 文字起こしのモデルは数 GB あるので、次のモデルや話者分けの前に手放す
    engine.unload()
    gc.collect()
    if hotwords:
        log(f"聞き取ってほしい語: {'、'.join(hotwords)}")
    others_text = _cross_check(cross_check, threads, samples, log, hotwords)

    log(f"話者を分けています: {diarizer.description}")
    diarizer.load()
    # 本人のマイクが別にあれば、相手側の人数は 1 人減る
    others = None if num_speakers is None else max(1, num_speakers - (1 if mic else 0))
    turns = diarizer.diarize(samples, others)
    diarizer.unload()
    utterances = split_by_speaker(segments, turns)
    # 録音ごとの開始のずれ。会議の時刻 = 録音の中の時刻 + ずれ
    main_offset = (main.estimated_start() - started_at).total_seconds()
    utterances = shift(utterances, main_offset)
    sources = {"main": {"path": str(main.path), "offset_sec": main_offset}}

    if mic is not None:
        mine = [Utterance(s.start, s.end, SELF_SPEAKER, s.text, s.words) for s in mic_segments]
        mic_offset = (mic.estimated_start() - started_at).total_seconds()
        utterances += shift(mine, mic_offset)
        sources["mic"] = {"path": str(mic.path), "offset_sec": mic_offset}

    utterances = merge(letter_names(utterances))
    cross = [
        {
            "engine": name,
            "segments": [
                _rounded(
                    {"start": s.start + main_offset, "end": s.end + main_offset, "text": s.text}
                )
                for s in found
            ],
        }
        for name, found in others_text
    ]
    (meeting_dir / TRANSCRIPT_MD).write_text(
        render(title, started_at, utterances), encoding="utf-8"
    )
    data = {
        "schema": 1,
        "started_at": started_at.isoformat(timespec="seconds"),
        "transcription": engine_name,
        "diarization": diarizer_name,
        "sources": sources,
        "utterances": [_rounded(asdict(u)) for u in utterances],
    }
    if cross:
        data["cross_check"] = cross
    if hotwords:
        data["hotwords"] = list(hotwords)
    (meeting_dir / TRANSCRIPT_JSON).write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    log(f"発言録を書きました: {meeting_dir / TRANSCRIPT_MD}")
    return utterances
