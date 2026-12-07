"""文字起こしと話者分けの候補を、同じ録音で動かして比べる（`meeting bench`）。

結果には会議の中身が入るので、リポジトリではなく PC のフォルダ（既定は models と同じ場所の bench）に書く。
"""

from __future__ import annotations

import gc
import json
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from meeting import asr, audio, diarize, gemini, models
from meeting.text import normalize

# 抜粋を区切る長さ（秒）
EXCERPT_SEC = 60
# Gemini の時刻は録音と数分までずれうるので、切り出した範囲の前後この秒数の発言で突き合わせる
GEMINI_MARGIN_SEC = 180


def cer(hypothesis: str, reference: str) -> float:
    """文字の誤り率（編集距離 ÷ 正解の文字数）。"""
    hyp, ref = normalize(hypothesis), normalize(reference)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def clock(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def parse_clock(text: str) -> float:
    """`90`、`1:30`、`01:01:30` を秒にする。"""
    parts = text.split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(text)
    sec = 0.0
    for p in parts:
        sec = sec * 60 + float(p)
    return sec


def bench_dir() -> Path:
    return models.models_dir().parent / "bench"


def _timed(fn):
    t = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - t


def run(
    path: Path,
    start: float,
    duration: float | None,
    asr_names: list[str],
    diarizer_names: list[str],
    threads: int,
    num_speakers: int | None = None,
    reference: str | None = None,
    out_dir: Path | None = None,
    log=print,
    gemini_text: str | None = None,
    hotwords: list[str] | tuple[str, ...] = (),
) -> Path:
    samples = audio.load(path, start, duration)
    clip_sec = audio.duration_of(samples)
    log(f"音声: {path.name}（{clock(start)} から {clip_sec:.0f} 秒）")

    all_engines = asr.engines(threads, hotwords)
    if hotwords:
        log(f"聞き取ってほしい語: {'、'.join(hotwords)}")
    all_diarizers = diarize.diarizers(threads)
    results = {
        "source": str(path),
        "start_sec": start,
        "clip_sec": clip_sec,
        "threads": threads,
        "num_speakers": num_speakers,
        "hotwords": list(hotwords),
        "asr": [],
        "diarization": [],
    }

    for name in asr_names:
        engine = all_engines[name]
        log(f"文字起こし: {engine.description}")
        entry = {"name": name, "description": engine.description}
        try:
            _, entry["load_sec"] = _timed(engine.load)
            segments, entry["run_sec"] = _timed(lambda e=engine: e.transcribe(samples))
            entry["rtf"] = entry["run_sec"] / clip_sec
            entry["segments"] = [asdict(s) for s in segments]
            message = (
                f"  {entry['run_sec']:.1f} 秒（1 時間の会議なら約 {entry['rtf'] * 60:.0f} 分）"
            )
            if reference is not None:
                entry["cer"] = cer("".join(s.text for s in segments), reference)
                message += f"、文字の誤り率 {entry['cer']:.1%}"
            log(message)
        except Exception as e:  # 1 つが失敗しても、ほかの候補は比べる
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()
            log(f"  失敗しました: {entry['error']}")
        finally:
            # 候補ごとに数 GB 使うので、次の候補の前に手放す
            engine.unload()
            gc.collect()
        results["asr"].append(entry)

    for name in diarizer_names:
        diarizer = all_diarizers[name]
        log(f"話者分け: {diarizer.description}")
        entry = {"name": name, "description": diarizer.description}
        try:
            _, entry["load_sec"] = _timed(diarizer.load)
            turns, entry["run_sec"] = _timed(lambda d=diarizer: d.diarize(samples, num_speakers))
            entry["rtf"] = entry["run_sec"] / clip_sec
            entry["speakers"] = len({t.speaker for t in turns})
            entry["turns"] = [asdict(t) for t in turns]
            log(f"  {entry['run_sec']:.1f} 秒、{entry['speakers']} 人")
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()
            log(f"  失敗しました: {entry['error']}")
        finally:
            diarizer.unload()
            gc.collect()
        results["diarization"].append(entry)

    if gemini_text is not None:
        results["gemini"] = _gemini(gemini_text, results, log)

    out_dir = out_dir or bench_dir() / f"{datetime.now():%Y%m%d-%H%M%S}_{path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(report(results), encoding="utf-8")
    # 会議の中身を含まない、数字だけの表
    (out_dir / "speed.md").write_text(speed_table(results), encoding="utf-8")
    log(f"結果を書きました: {out_dir}")
    return out_dir


def _gemini(text: str, results: dict, log) -> list[dict] | None:
    """Gemini の文字起こしのうち、切り出した範囲の発言。時刻は切り出しの始まりからの秒数。"""
    lines = gemini.parse(text)
    ok = [e for e in results["asr"] if "segments" in e]
    if not gemini.looks_like_transcript(lines) or not ok:
        log("Gemini の文字起こしとして読めなかったか、比べる文字起こしが無いので、並べません。")
        return None
    start, clip = results["start_sec"], results["clip_sec"]
    near = [
        line
        for line, t in zip(lines, gemini.line_times(lines), strict=True)
        if t is not None and start - GEMINI_MARGIN_SEC <= t < start + clip + GEMINI_MARGIN_SEC
    ]
    # 録音の時刻にした最初の候補の文字と突き合わせて、ずれを見積もる
    ours = [asr.Segment(start + s["start"], start + s["end"], s["text"]) for s in ok[0]["segments"]]
    offset, aligned = gemini.align(near, ours)
    log(f"Gemini の時刻を {offset:+.0f} 秒ずらして並べます。")
    return [
        {"time_sec": round(line.time_sec - start, 1), "name": line.name, "text": line.text}
        for line in aligned
        if line.time_sec is not None and start <= line.time_sec < start + clip
    ]


def speed_table(results: dict) -> str:
    """速さと誤り率の表。会議の中身は含まない。"""
    lines = [
        f"{results['clip_sec']:.0f} 秒の音声、CPU {results['threads']} スレッド。",
        "",
        "| 種類 | 候補 | 読み込み | 処理 | 1 時間の会議なら | 備考 |",
        "|---|---|---|---|---|---|",
    ]
    for kind, entries in (("文字起こし", results["asr"]), ("話者分け", results["diarization"])):
        for e in entries:
            if "error" in e:
                lines.append(f"| {kind} | {e['description']} | | | | 失敗: {e['error']} |")
                continue
            notes = []
            if "cer" in e:
                notes.append(f"文字の誤り率 {e['cer']:.1%}")
            if "speakers" in e:
                notes.append(f"{e['speakers']} 人")
            lines.append(
                f"| {kind} | {e['description']} | {e['load_sec']:.0f} 秒 | {e['run_sec']:.0f} 秒"
                f" | 約 {e['rtf'] * 60:.0f} 分 | {'、'.join(notes)} |"
            )
    return "\n".join(lines) + "\n"


def report(results: dict) -> str:
    """見比べるための Markdown。速さの表、文字起こしの抜粋、話者分けの抜粋。"""
    start = results["start_sec"]
    lines = [
        f"# モデル比較: {Path(results['source']).name}",
        "",
        f"録音の {clock(start)} から。",
        "",
        "## 速さ",
        "",
        speed_table(results).rstrip("\n"),
    ]

    ok_asr = [e for e in results["asr"] if "segments" in e]
    if ok_asr:
        lines += ["", f"## 文字起こしの抜粋（{EXCERPT_SEC} 秒ごと）"]
        end = results["clip_sec"]
        t = 0.0
        while t < end:
            lines += ["", f"### {clock(start + t)}〜{clock(start + min(t + EXCERPT_SEC, end))}", ""]
            for e in ok_asr:
                text = "".join(
                    s["text"] for s in e["segments"] if t <= s["start"] < t + EXCERPT_SEC
                )
                lines.append(f"- **{e['name']}**: {text or '（なし）'}")
            if results.get("gemini") is not None:
                said = " / ".join(
                    f"{g['name']}: {g['text']}"
                    for g in results["gemini"]
                    if t <= g["time_sec"] < t + EXCERPT_SEC
                )
                lines.append(f"- **gemini**: {said or '（なし）'}")
            t += EXCERPT_SEC

    ok_diar = [e for e in results["diarization"] if "turns" in e]
    if ok_asr and ok_diar:
        base = ok_asr[0]
        segments = [asr.Segment(s["start"], s["end"], s["text"]) for s in base["segments"]]
        for d in ok_diar:
            turns = [diarize.Turn(**t) for t in d["turns"]]
            speakers = diarize.assign_speakers(segments, turns)
            lines += ["", f"## 話者分け: {d['name']}（{base['name']} の文字に付けたもの）", ""]
            previous = object()
            for seg, speaker in zip(segments, speakers, strict=True):
                if speaker != previous:
                    lines.append(f"- {clock(start + seg.start)} **{speaker or '？'}**: {seg.text}")
                    previous = speaker
                else:
                    lines[-1] += seg.text
    return "\n".join(lines) + "\n"
