"""話者に実名を付ける。録画の画面、Gemini の文字起こし、声の特徴を合わせ、確かなものだけ確認なしで付ける。

残りは候補として残し、スキルの Claude が発言録から推し量るか、ユーザーに聞く（speaker_names）。
確認画面（review）で、声を聞きながら付けることもできる。
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from meeting import asr, gemini, screen, transcript
from meeting.transcript import SELF_SPEAKER, UNKNOWN_SPEAKER, Utterance


@dataclass
class Suggestion:
    speaker: str
    name: str = ""
    # 確認なしで付けてよいか
    confident: bool = False
    # 何から出した候補か（画面・Gemini・声）と、その根拠
    source: str = ""
    detail: str = ""
    candidates: list[str] = field(default_factory=list)


def load(meeting_dir: Path) -> tuple[dict, list[Utterance]]:
    data = json.loads((meeting_dir / transcript.TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    utterances = [
        Utterance(
            u["start"],
            u["end"],
            u["speaker"],
            u["text"],
            tuple(asr.Word(**w) for w in u.get("words", ())),
        )
        for u in data["utterances"]
    ]
    return data, utterances


def speakers_to_name(utterances: list[Utterance]) -> list[str]:
    """名前を付ける対象。本人と不明は除く。"""
    seen = dict.fromkeys(u.speaker for u in utterances)
    return [s for s in seen if s not in (SELF_SPEAKER, UNKNOWN_SPEAKER)]


def regroup(
    utterances: list[Utterance],
    lines: list,
    turns: list[screen.Turn] = (),
    lag: float = screen.DEFAULT_LAG,
) -> tuple[list[Utterance], dict[str, str], dict[str, str]]:
    """誰の発言か分かったものを、名前ごとの話者にまとめ直す。

    手がかりは Gemini の文字起こし（lines）と、録画の画面で話していると示された人（turns）。
    どちらも会議アプリの参加者の表示名なので、声の近さで分けた話者より確かとみなす。
    10/15 と 10/6 の会議では、声で分けた話者ごとに名前を付けると Gemini と合う文字は 88% ほどで、
    発言ごとに付けると 97% ほどだった。画面の名前を発言ごとに付けても 97% ほど、
    Gemini で分かる発言は Gemini、残りを画面で付けると 98%・97% だった。

    発言ごとに Gemini → 画面の順に名前を探し、どちらも無ければ、声で分けた話者の名前が
    Gemini か画面で確かならその名前を付ける。どれでもなければ声で分けた話者のまま。
    画面で自分の枠（「あなた」）が光っていた発言は本人にする。本人のマイクの発言はそのまま。
    話者は最初に話した順に 話者A… と呼び直す。
    (まとめ直した発言, 話者 → 名前, 話者 → 手がかり)。
    """
    by_gemini = gemini.utterance_names(utterances, lines) if lines else {}
    by_screen = screen.utterance_names(utterances, turns, lag) if turns else {}
    speaker_gemini = gemini.best_names(gemini.vote(utterances, lines)) if lines else {}
    speaker_screen = (
        screen.best_names(screen.speaker_votes(utterances, turns, lag)) if turns else {}
    )
    by_speaker: dict[str, tuple[str, str]] = {}
    for sp, (name, _, ok) in speaker_screen.items():
        if ok:
            by_speaker[sp] = (name, "画面")
    for sp, (name, _, ok) in speaker_gemini.items():
        if ok:
            by_speaker[sp] = (name, "Gemini")
    labels: dict = {SELF_SPEAKER: SELF_SPEAKER, UNKNOWN_SPEAKER: UNKNOWN_SPEAKER}
    names: dict[str, str] = {}
    sources: dict[str, set[str]] = {}
    result = []
    for i, u in enumerate(utterances):
        found = None
        if u.speaker != SELF_SPEAKER:
            if i in by_gemini:
                found = (by_gemini[i], "Gemini")
            elif i in by_screen:
                found = (by_screen[i], "画面")
            elif u.speaker != UNKNOWN_SPEAKER:
                found = by_speaker.get(u.speaker)
        if found and (found[0] == SELF_SPEAKER or screen.is_self(found[0])):
            key = SELF_SPEAKER
        else:
            key = ("名前", found[0]) if found else u.speaker
        if key not in labels:
            labels[key] = f"話者{transcript.letter(len(labels) - 2)}"
            if found:
                names[labels[key]] = found[0]
        if found and key != SELF_SPEAKER:
            sources.setdefault(labels[key], set()).add(found[1])
        result.append(Utterance(u.start, u.end, labels[key], u.text, u.words))
    order = ["画面", "Gemini"]
    joined = {k: "・".join(x for x in order if x in v) for k, v in sources.items()}
    return result, names, joined


def suggest(
    speakers: list[str],
    voice: dict[str, tuple[str | None, float, bool]],
    gemini_best: dict[str, tuple[str, float, bool]],
    known_names: list[str],
    grouped: dict[str, str] | None = None,
    grouped_sources: dict[str, str] | None = None,
) -> dict[str, Suggestion]:
    """候補をまとめる。画面か Gemini で発言ごとにまとめた名前 → 声 → Gemini の順に信頼する。"""
    grouped = grouped or {}
    grouped_sources = grouped_sources or {}
    result = {}
    for speaker in speakers:
        s = Suggestion(speaker)
        v_name, v_score, v_ok = voice.get(speaker, (None, 0.0, False))
        g_name, g_share, g_ok = gemini_best.get(speaker, ("", 0.0, False))
        if speaker in grouped:
            source = grouped_sources.get(speaker, "Gemini")
            s.name, s.confident, s.source = grouped[speaker], True, source
            what = {
                "画面": "録画の画面",
                "Gemini": "Gemini の文字起こし",
                "画面・Gemini": "録画の画面と Gemini の文字起こし",
            }.get(source, source)
            s.detail = f"{what}で、この人の発言とされたものをまとめた"
        elif v_ok:
            s.name, s.confident, s.source = v_name, True, "声"
            s.detail = f"保存済みの声と似ている（類似度 {v_score:.2f}）"
        elif g_ok:
            s.name, s.confident, s.source = g_name, True, "Gemini"
            s.detail = f"Gemini の文字起こしと {g_share:.0%} 一致"
        elif g_name:
            s.name, s.source = g_name, "Gemini"
            s.detail = f"Gemini の文字起こしと {g_share:.0%} 一致（低め）"
        elif v_name:
            s.name, s.source = v_name, "声"
            s.detail = f"保存済みの声とやや似ている（類似度 {v_score:.2f}）"
        candidates = [grouped.get(speaker), v_name, g_name]
        s.candidates = [c for c in dict.fromkeys([*candidates, *known_names]) if c]
        result[speaker] = s

    # 同じ名前が 2 人に自信ありで付いたら、確認に回す。画面や Gemini でまとめた話者はそのまま
    by_name: dict[str, list[Suggestion]] = {}
    for s in result.values():
        if s.confident:
            by_name.setdefault(s.name, []).append(s)
    for same in by_name.values():
        if len(same) > 1:
            for s in same:
                if s.speaker not in grouped:
                    s.confident = False
                    s.detail += "（ほかの話者にも同じ名前の候補）"
    return result


def apply(
    meeting_dir: Path, names: dict[str, str], utterances: list[Utterance] | None = None
) -> Path:
    """名前を transcript.json に記録し、transcript.md を実名で書き直す。

    同じ人が 2 つに分かれていた場合は、同じ名前を付ければ 1 人にまとまる。
    utterances を渡すと、発言ごとの話者もそれに替える（regroup でまとめ直したとき）。
    """
    data, current = load(meeting_dir)
    if utterances is None:
        utterances = current
    for u, saved in zip(utterances, data["utterances"], strict=True):
        saved["speaker"] = u.speaker
    names = {k: v.strip() for k, v in names.items() if v and v.strip()}
    data["names"] = names
    (meeting_dir / transcript.TRANSCRIPT_JSON).write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    renamed = [
        Utterance(u.start, u.end, names.get(u.speaker, u.speaker), u.text, u.words)
        for u in utterances
    ]
    manifest = json.loads((meeting_dir / "meeting.json").read_text(encoding="utf-8"))
    md = transcript.render(
        manifest["title"],
        datetime.fromisoformat(manifest["started_at"]),
        transcript.merge(renamed),
    )
    path = meeting_dir / transcript.TRANSCRIPT_MD
    path.write_text(md, encoding="utf-8")
    return path


def voice_embeddings(data: dict, utterances, speakers, threads: int, log):
    """話者ごとの声の特徴。(録音, 録音の時刻のずれ, 話者 → 特徴)。録音が読めなければ (None, …, {})。"""
    from meeting import audio, voices

    main = data.get("sources", {}).get("main", {})
    samples, offset, embeddings = None, float(main.get("offset_sec", 0.0)), {}
    try:
        samples = audio.load(Path(main["path"]))
    except (KeyError, audio.AudioError) as e:
        log(f"録音を読めないので、声の特徴は使いません: {e}")
        return None, offset, {}
    log("声の特徴を比べています")
    extractor = voices.Extractor(threads)
    for speaker in speakers:
        spans = voices.clips_for(utterances, speaker)
        emb = voices.speaker_embedding(extractor, samples, spans, offset)
        if emb is not None:
            embeddings[speaker] = emb
    return samples, offset, embeddings


def remember_voices(
    meeting_dir: Path,
    names: dict[str, str],
    embeddings: dict,
    utterances,
    log=lambda message: None,
) -> None:
    """この会議で名前の決まった人の声の特徴を保存する。付け直したときは、前の分を外してから入れ直す。

    話した時間の合計が voices.MIN_SAVE_SEC に満たない人は、名前が付いていても声は保存しない。
    """
    from meeting import voices
    from meeting.meeting import meeting_key, same_meeting

    store = voices.Store()
    # 同じ会議を処理し直した（フォルダ名に _2 などが付いた）ときも、前の分を外して数え直す
    key = meeting_key(meeting_dir)
    for old in {m for p in store.profiles.values() for m in p.samples if same_meeting(m, key)}:
        store.forget_meeting(old)
    for speaker, name in names.items():
        if not (name and name.strip()) or speaker not in embeddings:
            continue
        seconds = voices.speech_seconds(utterances, speaker)
        if seconds < voices.MIN_SAVE_SEC:
            log(f"{name.strip()}: 話した時間が {seconds:.0f} 秒と短いので、声の特徴は保存しません")
            continue
        store.add(name.strip(), embeddings[speaker], key)
    store.save()


def run(
    meeting_dir: Path,
    threads: int,
    gemini_text: str | None = None,
    interactive: bool = False,
    open_browser: bool = True,
    log=lambda message: print(message, file=sys.stderr),
) -> dict[str, str]:
    """名前を付けて発言録を書き直し、名前の決まった人の声の特徴を保存する。

    interactive なら、確かでない話者が残るときに確認画面を出す。そうでなければ、
    その候補を transcript.json に残す（speaker_names で一覧し、あとから付ける）。
    """
    from meeting import speaker_names, voices
    from meeting.review import Review

    data, utterances = load(meeting_dir)
    # Gemini の文字起こしは、渡されなければ会議フォルダに残したもの（gemini.json）を使う
    lines = gemini.parse(gemini_text) if gemini_text else gemini.load(meeting_dir)
    if not gemini.looks_like_transcript(lines):
        lines = []
    # 録画の画面で話していると示された人（speaking.json）
    turns, same_file = screen.load(meeting_dir)
    grouped, grouped_sources = {}, {}
    if turns:
        span = screen.LAG_RANGE_SAME if same_file else screen.LAG_RANGE_OTHER
        lag = screen.estimate_lag(utterances, turns, span)
        log(f"録画の画面と突き合わせています（画面の表示の遅れ {lag:+.2f} 秒）")
    else:
        lag = screen.DEFAULT_LAG
    if lines:
        log("Gemini の文字起こしと突き合わせています")
    if lines or turns:
        utterances, grouped, grouped_sources = regroup(utterances, lines, turns, lag)
    speakers = speakers_to_name(utterances)
    if not speakers:
        if lines or turns:
            apply(meeting_dir, {}, utterances)
        return {}
    manifest = json.loads((meeting_dir / "meeting.json").read_text(encoding="utf-8"))

    store = voices.Store()
    samples, offset, embeddings = voice_embeddings(data, utterances, speakers, threads, log)
    voice = {sp: store.match(emb) for sp, emb in embeddings.items()}

    gemini_best = gemini.best_names(gemini.vote(utterances, lines)) if lines else {}

    known = sorted(store.profiles) + sorted(gemini.speakers(lines))
    known += sorted({t.name for t in turns if t.name != SELF_SPEAKER})
    suggestions = suggest(speakers, voice, gemini_best, known, grouped, grouped_sources)
    names = {sp: s.name for sp, s in suggestions.items() if s.confident}
    if interactive and any(not s.confident for s in suggestions.values()):
        review = Review(manifest["title"], suggestions, utterances, samples, offset)
        names = review.run(open_browser=open_browser, log=log)

    apply(meeting_dir, names, utterances)
    speaker_names.save_suggestions(
        meeting_dir, {sp: s for sp, s in suggestions.items() if not (names.get(sp) or "").strip()}
    )
    remember_voices(meeting_dir, names, embeddings, utterances, log)
    named = sum(1 for n in names.values() if n and n.strip())
    log(f"{len(speakers)} 人中 {named} 人に名前を付けました")
    return names
