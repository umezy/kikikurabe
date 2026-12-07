"""コマンド `meeting` の入口。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from meeting import __version__, config, media, meeting


def _cmd_process(args: argparse.Namespace) -> int:
    cfg = config.load()
    if not media.ffprobe_available():
        print(
            "ffprobe が見つからないため、録音の長さと開始時刻はファイルの更新時刻から推定します。",
            file=sys.stderr,
        )
    paths = [Path(p) for p in args.files]
    if args.mic:
        paths.append(Path(args.mic))
    inputs = meeting.read_inputs(paths)
    mic = inputs[-1] if args.mic else None
    if mic is not None and mic.kind not in ("audio", "video"):
        raise meeting.InputError(f"--mic には録音のファイルを指定してください: {args.mic}")
    main = next((i for i in inputs if i.kind in ("audio", "video") and i is not mic), None)
    if main is None:
        raise meeting.InputError("--mic のほかに、相手の声の録音を 1 つ指定してください。")

    started_at = meeting.estimate_start(inputs)
    title = args.title or meeting.default_title(inputs)
    output_dir = (Path(args.output) if args.output else cfg.output_dir).resolve()
    meeting_dir = meeting.create_meeting_dir(output_dir, title, started_at)
    meeting.write_manifest(meeting_dir, title, started_at, inputs, mic=mic)
    print(f"会議フォルダを作りました: {meeting_dir}")
    if args.no_transcribe:
        return 0

    try:
        from meeting import asr, audio, diarize, transcript
    except ImportError as e:
        raise meeting.InputError(
            f"文字起こしのライブラリが入っていません（{e.name}）。"
            '`pip install -e ".[asr]"` で入れてください。'
        ) from e
    engine = cfg.models.transcription or asr.DEFAULT_ENGINE
    diarizer = cfg.models.diarization or diarize.DEFAULT_DIARIZER
    # 突き合わせのモデルは、処理のたびの指定 → 設定ファイル → 既定 の順に決める
    if args.cross_check is not None:
        cross_check = [n.strip() for n in args.cross_check.split(",") if n.strip()]
    elif args.quick:
        cross_check = list(asr.QUICK_CROSS_CHECK)
    elif cfg.models.cross_check is not None:
        cross_check = cfg.models.cross_check
    else:
        cross_check = asr.DEFAULT_CROSS_CHECK
    # 発言録の元にするモデルと同じものは、突き合わせても意味がない
    cross_check = [n for n in dict.fromkeys(cross_check) if n != engine]
    available = asr.engines(1)
    _check_model("models.transcription", engine, available)
    for name in cross_check:
        _check_model("突き合わせのモデル（--cross-check か models.cross_check）", name, available)
    _check_model("models.diarization", diarizer, diarize.diarizers(1))
    if main.duration_sec:
        minutes = asr.estimate_minutes(main.duration_sec, engine, cross_check)
        used = "、".join(cross_check) if cross_check else "なし"
        print(
            f"録音 {round(main.duration_sec / 60)} 分を処理します（突き合わせ: {used}）。"
            f"終わるまで {minutes} 分ほどの見込みです。"
        )
    gemini_text = _gemini_text(inputs)
    hotwords = _hotwords(gemini_text) if args.hotwords else []
    try:
        transcript.run(
            meeting_dir,
            title,
            started_at,
            main,
            mic,
            engine,
            diarizer,
            args.threads,
            num_speakers=args.speakers,
            cross_check=cross_check,
            hotwords=hotwords,
        )
    except audio.AudioError as e:
        raise meeting.InputError(str(e)) from e
    if gemini_text:
        _save_gemini(meeting_dir, gemini_text)
    if not args.no_screen:
        _read_screen(meeting_dir, started_at, inputs, main)
    # 資料は、名前の札を除くために Gemini と画面の名前が分かってから読む
    _read_materials(meeting_dir, title, started_at, inputs)
    if not args.no_names:
        _name_speakers(meeting_dir, args, gemini_text)
    print(f"発言録を作りました: {meeting_dir / transcript.TRANSCRIPT_MD}")
    _show_unnamed(meeting_dir)
    print(f'続きは `meeting minutes "{meeting_dir}"` で、議事録づくりの依頼を書きます。')
    return 0


def _hotwords(gemini_text: str | None) -> list[str]:
    """Gemini メモで話していた人の名前と辞書の語から、文字起こしのモデルに渡す語を選ぶ。"""
    from meeting import dictionary, hotwords

    return hotwords.collect(gemini_text, dictionary.load())


def _show_unnamed(meeting_dir: Path) -> None:
    from meeting import speaker_names

    print(speaker_names.describe(meeting_dir))


def _cmd_minutes(args: argparse.Namespace) -> int:
    from meeting import handoff

    meeting_dir = _meeting_folder(args.folder)
    if args.gemini:
        _save_gemini(meeting_dir, _read_gemini(args.gemini))
    try:
        result = handoff.step(meeting_dir, restart=args.restart, force=args.force)
    except handoff.HandoffError as e:
        raise meeting.InputError(str(e)) from e
    print(result.message)
    return 1 if result.waiting else 0


def _meeting_folder(folder: str) -> Path:
    from meeting import transcript

    meeting_dir = Path(folder).resolve()
    if not (meeting_dir / transcript.TRANSCRIPT_JSON).exists():
        raise meeting.InputError(f"発言録がまだありません: {meeting_dir}")
    return meeting_dir


def _read_gemini(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise meeting.InputError(f"Gemini の文字起こしを読めません: {path}") from e


def _save_gemini(meeting_dir: Path, text: str) -> None:
    """Gemini の文字起こしを、誤りを直す手がかりとして会議フォルダに残す。"""
    from meeting import gemini, naming

    _, utterances = naming.load(meeting_dir)
    if gemini.save(meeting_dir, text, utterances):
        print("Gemini の文字起こしを、誤りを直す手がかりとして残しました。", file=sys.stderr)
    else:
        print(
            "Gemini の文字起こしとして読めなかったので、手がかりには使いません。", file=sys.stderr
        )


def _participant_names(meeting_dir: Path) -> list[str]:
    """分かっている参加者の名前。Gemini の表示名、画面で読んだ名前、保存済みの声の名前。"""
    from meeting import gemini, screen, voices
    from meeting.transcript import SELF_SPEAKER

    names = gemini.speakers(gemini.load(meeting_dir))
    names += [t.name for t in screen.load(meeting_dir)[0] if t.name != SELF_SPEAKER]
    names += list(voices.Store().profiles)
    return list(dict.fromkeys(names))


def _read_materials(meeting_dir: Path, title: str, started_at, inputs) -> None:
    from meeting import materials

    try:
        materials.run(meeting_dir, title, started_at, inputs, names=_participant_names(meeting_dir))
    except materials.MaterialsError as e:
        # 資料が読めなくても、発言録と議事録は作れる
        print(f"録画の資料を読み取れませんでした: {e}", file=sys.stderr)


def _read_screen(meeting_dir: Path, started_at, inputs, main) -> None:
    """録画の画面から、話している人を読む（Meet の録画、Meet や Discord の画面の録画）。"""
    from meeting import gemini, screen, voices

    # 読み違えた名前を寄せる先。Gemini の表示名と、保存済みの声の名前
    known = sorted(gemini.speakers(gemini.load(meeting_dir)))
    known += sorted(voices.Store().profiles)
    try:
        screen.run(meeting_dir, started_at, inputs, main, known=known)
    except screen.ScreenError as e:
        # 画面が読めなくても、声と Gemini で名前を付けられる
        print(f"録画の画面を読み取れませんでした: {e}", file=sys.stderr)


def _screen_for_folder(meeting_dir: Path) -> None:
    """会議フォルダにまだ画面の読み取り（speaking.json）が無ければ、元の録画から読む。"""
    import json
    from datetime import datetime

    from meeting import screen, transcript

    if (meeting_dir / screen.SPEAKING_JSON).exists():
        return
    manifest = json.loads((meeting_dir / meeting.MANIFEST_NAME).read_text(encoding="utf-8"))
    videos = [Path(i["path"]) for i in manifest.get("inputs", []) if i.get("kind") == "video"]
    videos = [v for v in videos if v.is_file()]
    if not videos:
        return
    data = json.loads((meeting_dir / transcript.TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    main_path = Path(data.get("sources", {}).get("main", {}).get("path", ""))
    paths = videos + ([main_path] if main_path.is_file() and main_path not in videos else [])
    inputs = meeting.read_inputs(paths)
    main = next((i for i in inputs if i.path == main_path.resolve()), inputs[0])
    _read_screen(meeting_dir, datetime.fromisoformat(manifest["started_at"]), inputs, main)


def _gemini_text(inputs) -> str | None:
    """渡された文字の資料のうち、Gemini の文字起こしらしいもの。"""
    from meeting import gemini

    for i in inputs:
        if i.kind == "text" and i.path.suffix.lower() in (".txt", ".md"):
            text = i.path.read_text(encoding="utf-8", errors="replace")
            if gemini.looks_like_transcript(gemini.parse(text)):
                return text
    return None


def _name_speakers(meeting_dir: Path, args, gemini_text: str | None) -> None:
    from meeting import naming

    naming.run(
        meeting_dir,
        args.threads,
        gemini_text=gemini_text,
        interactive=getattr(args, "review", False),
        open_browser=not getattr(args, "no_browser", False),
    )


def _cmd_names(args: argparse.Namespace) -> int:
    from meeting import speaker_names, transcript

    meeting_dir = _meeting_folder(args.folder)
    if args.set:
        try:
            assignments = speaker_names.parse_assignments(args.set)
            speaker_names.assign(meeting_dir, assignments, args.threads)
        except speaker_names.AssignError as e:
            raise meeting.InputError(str(e)) from e
        print(f"発言録を書き直しました: {meeting_dir / transcript.TRANSCRIPT_MD}")
        _show_unnamed(meeting_dir)
        return 0
    if args.list:
        _show_unnamed(meeting_dir)
        return 0
    gemini_text = None
    if args.gemini:
        gemini_text = _read_gemini(args.gemini)
        _save_gemini(meeting_dir, gemini_text)
    if not args.no_screen:
        _screen_for_folder(meeting_dir)
    _name_speakers(meeting_dir, args, gemini_text)
    print(f"発言録を書き直しました: {meeting_dir / transcript.TRANSCRIPT_MD}")
    _show_unnamed(meeting_dir)
    return 0


def _cmd_voices(args: argparse.Namespace) -> int:
    from meeting import voices

    store = voices.Store()
    if args.delete:
        if not store.remove(args.delete):
            raise meeting.InputError(f"その名前の声は保存されていません: {args.delete}")
        store.save()
        print(f"{args.delete} さんの声の特徴を消しました。")
        return 0
    if not store.profiles:
        print("保存している声の特徴はありません。")
    for p in sorted(store.profiles.values(), key=lambda p: p.name):
        print(f"{p.name}（会議 {p.meetings} 回分、更新 {p.updated_at[:10]}）")
    print(f"保存場所: {store.path}")
    return 0


def _check_model(key: str, name: str, available: dict) -> None:
    if name not in available:
        raise config.ConfigError(
            f"設定の {key} に知らないモデルがあります: {name}（使えるのは {', '.join(available)}）"
        )


def _cmd_config(args: argparse.Namespace) -> int:
    if args.init:
        path, created = config.write_default()
        print(
            f"設定ファイルを作りました: {path}"
            if created
            else f"設定ファイルはすでにあります: {path}"
        )
    path = config.config_path()
    cfg = config.load(path)
    print(f"設定ファイル: {path}{'' if path.exists() else '（まだ無いので既定値を使用）'}")
    print(f"保存先: {cfg.output_dir}")
    print(f"音声を残す日数: {cfg.keep_audio_days}")
    print(f"文字起こしのモデル: {cfg.models.transcription or '（未設定）'}")
    cross_check = cfg.models.cross_check
    print(
        "突き合わせに使うモデル: "
        + ("（未設定）" if cross_check is None else "、".join(cross_check) or "（使わない）")
    )
    print(f"話者分けのモデル: {cfg.models.diarization or '（未設定）'}")
    from meeting import dictionary

    if args.init:
        path, created = dictionary.write_template()
        if created:
            print(f"辞書を作りました: {path}")
    path = dictionary.dictionary_path()
    words = dictionary.load(path)
    print(
        f"辞書: {path}（{len(words)} 語）"
        + ("" if path.exists() else "（まだ無い。--init で作る）")
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    try:
        from meeting import asr, audio, bench, diarize
    except ImportError as e:
        print(
            f"比べるためのライブラリが入っていません（{e.name}）。"
            '`pip install -e ".[asr]"` で入れてください。',
            file=sys.stderr,
        )
        return 1
    asr_names = _names(args.asr, asr.engines(args.threads), "--asr")
    diarizer_names = _names(args.diarization, diarize.diarizers(args.threads), "--diarization")
    reference = None
    if args.reference:
        try:
            reference = Path(args.reference).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise meeting.InputError(f"正しい文字起こしを読めません: {args.reference}") from e
    gemini_text = _read_gemini(args.gemini) if args.gemini else None
    try:
        start = bench.parse_clock(args.start)
        duration = bench.parse_clock(args.duration) if args.duration else None
    except ValueError as e:
        raise meeting.InputError(f"時刻は 90、1:30、01:01:30 のように書いてください: {e}") from e
    try:
        bench.run(
            Path(args.file),
            start,
            duration,
            asr_names,
            diarizer_names,
            args.threads,
            num_speakers=args.speakers,
            reference=reference,
            out_dir=Path(args.output).resolve() if args.output else None,
            gemini_text=gemini_text,
            hotwords=_hotwords(gemini_text) if args.hotwords else (),
        )
    except audio.AudioError as e:
        raise meeting.InputError(str(e)) from e
    return 0


def _names(text: str | None, available: dict, option: str) -> list[str]:
    if text is None:
        return list(available)
    if text == "":
        return []
    names = [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in available]
    if unknown:
        raise meeting.InputError(
            f"{option} に知らない名前があります: {', '.join(unknown)}"
            f"（使えるのは {', '.join(available)}）"
        )
    return names


def _default_threads() -> int:
    """物理コアの数の見当（論理プロセッサの半分）。"""
    return max(1, (os.cpu_count() or 2) // 2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meeting", description="会議の録音から、実名つきの発言録と議事録を作ります。"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="コマンド")

    p = sub.add_parser("process", help="録音・録画などを渡して、会議を処理する")
    p.add_argument("files", nargs="+", metavar="ファイル", help="録音・録画・文字の資料")
    p.add_argument("--title", help="会議名（省略すると最初の録音のファイル名）")
    p.add_argument(
        "--output", metavar="フォルダ", help="保存先（省略すると設定ファイルの output_dir）"
    )
    p.add_argument("--mic", metavar="ファイル", help="本人のマイクだけを別に録ったファイル")
    p.add_argument("--speakers", type=int, help="参加した人数（分かっていれば）")
    p.add_argument(
        "--quick",
        action="store_true",
        help="急ぐとき。突き合わせを Qwen3-ASR 0.6B だけにする（1 時間の会議で 20 分ほど。誤りは少し増える）",
    )
    p.add_argument(
        "--cross-check",
        metavar="モデル,…",
        help="突き合わせのモデルをカンマ区切りで（空にすると突き合わせない）。設定ファイルより優先",
    )
    p.add_argument(
        "--hotwords",
        action="store_true",
        help="Gemini メモで話していた人の名前と辞書の語を、突き合わせのモデルに聞き取りの手がかりとして渡す",
    )
    p.add_argument("--threads", type=int, default=_default_threads())
    p.add_argument(
        "--no-transcribe", action="store_true", help="会議フォルダだけ作り、文字起こしはしない"
    )
    p.add_argument("--no-names", action="store_true", help="話者に名前を付けない")
    p.add_argument("--no-screen", action="store_true", help="録画の画面から話している人を読まない")
    p.set_defaults(func=_cmd_process)

    p = sub.add_parser("names", help="話者の名前を一覧する・付ける・付け直す")
    p.add_argument("folder", metavar="会議フォルダ")
    p.add_argument(
        "--set",
        action="append",
        metavar="話者=名前",
        help="名前を付ける（例: 話者C=山田）。付いている名前を左に書くと付け直す。右を空にすると外す",
    )
    p.add_argument("--list", action="store_true", help="名前の付いていない話者を一覧するだけ")
    p.add_argument("--gemini", metavar="ファイル", help="Gemini メモの文字起こしを書き出したもの")
    p.add_argument("--threads", type=int, default=_default_threads())
    p.add_argument("--no-screen", action="store_true", help="録画の画面から話している人を読まない")
    p.add_argument(
        "--review", action="store_true", help="確かでない話者が残れば、確認画面で声を聞いて付ける"
    )
    p.add_argument(
        "--no-browser", action="store_true", help="確認画面をブラウザで開かず、アドレスだけ出す"
    )
    p.set_defaults(func=_cmd_names)

    p = sub.add_parser(
        "minutes",
        help="議事録づくりを 1 段階進める（Claude への依頼を書き、答えを取り込む）",
    )
    p.add_argument("folder", metavar="会議フォルダ")
    p.add_argument(
        "--gemini", metavar="ファイル", help="Gemini メモの文字起こし（誤りを直す手がかりにする）"
    )
    p.add_argument("--restart", action="store_true", help="途中までの依頼と答えを消して始め直す")
    p.add_argument("--force", action="store_true", help="読めない答えを使わずに次へ進む")
    p.set_defaults(func=_cmd_minutes)

    p = sub.add_parser("voices", help="保存している声の特徴を一覧する・消す")
    p.add_argument("--delete", metavar="名前", help="この人の声の特徴を消す")
    p.set_defaults(func=_cmd_voices)

    p = sub.add_parser("config", help="設定を表示する")
    p.add_argument("--init", action="store_true", help="設定ファイルが無ければ作る")
    p.set_defaults(func=_cmd_config)

    p = sub.add_parser("bench", help="文字起こしと話者分けの候補を、同じ録音で比べる")
    p.add_argument("file", metavar="ファイル", help="録音・録画")
    p.add_argument("--start", default="0", help="切り出しの開始（例: 10:00）")
    p.add_argument("--duration", help="切り出す長さ（例: 10:00。省略すると最後まで）")
    p.add_argument(
        "--asr", help="比べる文字起こしをカンマ区切りで（省略するとすべて、空なら比べない）"
    )
    p.add_argument("--diarization", help="比べる話者分けをカンマ区切りで（同上）")
    p.add_argument("--speakers", type=int, help="話している人数（分かっていれば）")
    p.add_argument("--reference", metavar="ファイル", help="正しい文字起こし（文字の誤り率を測る）")
    p.add_argument(
        "--gemini", metavar="ファイル", help="Gemini メモの文字起こし（抜粋に並べて見比べる）"
    )
    p.add_argument(
        "--hotwords",
        action="store_true",
        help="Gemini メモの名前と辞書の語を、文字起こしのモデルに聞き取りの手がかりとして渡す",
    )
    p.add_argument("--threads", type=int, default=_default_threads())
    p.add_argument("--output", metavar="フォルダ", help="結果の保存先")
    p.set_defaults(func=_cmd_bench)
    return parser


def _tolerate_unencodable_output() -> None:
    """UTF-8 で書き出し、表示できない文字があっても処理そのものを失敗にしない。

    Windows ではパイプに書き出すと cp932 になり、Claude Code（スキル）が読むと文字化けする。
    また、行ごとに書き出して、結果（stdout）と途中経過（stderr）の順番が入れ替わらないようにする。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def main(argv: list[str] | None = None) -> int:
    _tolerate_unencodable_output()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (config.ConfigError, meeting.InputError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
