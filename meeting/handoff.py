"""Claude に頼む仕事を、会議フォルダの work フォルダに依頼のファイルとして書き、答えのファイルを取り込む。

依頼を読んで答えを書くのは、スキル（SKILL.md）を動かしている Claude。依頼が多いときは
サブエージェントに 3 件ずつまとめて任せれば、並んで進み、スキルの会話も長くならない。
`meeting minutes 会議フォルダ` を実行するたびに、答えを取り込んで次の段階の依頼を書く。

1. 突き合わせ（ほかのモデルでも文字にしてあれば）: 会議を 5 分ずつに区切り、発言ごとの文字を書いてもらう
2. 修正: 10 分ずつに区切り、資料・チャット・Gemini の文字起こし・辞書を手がかりに誤りを直す案を出してもらう
3. 議事録: 直した発言録の全部から書いてもらう

修正までを当てたら、発言録（transcript.json と transcript.md）と corrections.md を書き直す。
議事録を書いたら work フォルダは消す。作り直すときも、音声認識のままの文字から始める。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from meeting import crosscheck, dictionary, gemini, minutes, naming
from meeting.transcript import TRANSCRIPT_JSON, by_time

WORK_DIR = "work"
STATE_JSON = "state.json"
SCHEMA = 1


@dataclass(frozen=True)
class Stage:
    key: str
    # 依頼のファイル名の頭と、表示の名前
    prefix: str
    title: str
    # 答えのファイルの拡張子
    suffix: str


CROSSCHECK = Stage("crosscheck", "crosscheck", "文字起こしの突き合わせ", ".json")
CORRECTIONS = Stage("corrections", "corrections", "文字起こしの誤りの修正", ".json")
MINUTES = Stage("minutes", "minutes", "議事録", ".md")
STAGES = {s.key: s for s in (CROSSCHECK, CORRECTIONS, MINUTES)}


class HandoffError(Exception):
    """依頼を書けない、または進められないときのエラー。"""


@dataclass
class Result:
    # 議事録まで書き終えたか
    done: bool
    # 答えが足りない・読めないので進めなかったか
    waiting: bool
    message: str
    path: Path | None = None


def request_path(work: Path, name: str) -> Path:
    return work / f"{name}_request.md"


def answer_path(work: Path, name: str, stage: Stage) -> Path:
    return work / f"{name}_answer{stage.suffix}"


def _request_text(title: str, stage: Stage, k: int, n: int, answer: Path, prompt: str) -> str:
    count = f" {k}/{n}" if n > 1 else ""
    return (
        f"# 依頼: {title}（{stage.title}{count}）\n\n"
        "この依頼への答えは、いちばん下の指示どおりの形だけを、次のファイルに UTF-8 で書いてください。"
        "前置きや説明は書きません。\n\n"
        f"{answer}\n\n---\n\n{prompt}\n"
    )


def _read_state(work: Path) -> dict | None:
    path = work / STATE_JSON
    if not path.exists():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("schema") != SCHEMA:
        raise HandoffError(f"作業のファイルの形が違います。--restart で始め直してください: {path}")
    return state


def _write_state(work: Path, state: dict) -> None:
    (work / STATE_JSON).write_text(
        json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


def _write_requests(meeting_dir: Path, state: dict, prompts: list[tuple[list[int], str]]) -> None:
    """段階の依頼を書き、作業の状態を記録する。前の段階の依頼と答えは消す。"""
    work = meeting_dir / WORK_DIR
    work.mkdir(exist_ok=True)
    for old in [*work.glob("*_request.md"), *work.glob("*_answer.*")]:
        old.unlink()
    stage = STAGES[state["stage"]]
    manifest = json.loads((meeting_dir / "meeting.json").read_text(encoding="utf-8"))
    requests = []
    for k, (indices, prompt) in enumerate(prompts, 1):
        name = f"{stage.prefix}{k:02d}" if len(prompts) > 1 else stage.prefix
        answer = answer_path(work, name, stage)
        text = _request_text(manifest["title"], stage, k, len(prompts), answer, prompt)
        request_path(work, name).write_text(text, encoding="utf-8")
        requests.append({"name": name, "indices": indices})
    state["requests"] = requests
    _write_state(work, state)


def _instructions(meeting_dir: Path, state: dict, names: list[str] | None = None) -> str:
    """依頼と答えのファイルの一覧と、次にすること。names を渡すとその依頼だけ。"""
    work = meeting_dir / WORK_DIR
    stage = STAGES[state["stage"]]
    lines = []
    for r in state["requests"]:
        if names is None or r["name"] in names:
            request = request_path(work, r["name"])
            lines.append(f"- {request} → {answer_path(work, r['name'], stage).name}")
    return "\n".join(lines)


def _again(meeting_dir: Path) -> str:
    return f'すべて書いたら、もう一度 `meeting minutes "{meeting_dir}"` を実行してください。'


def _announce(meeting_dir: Path, state: dict) -> Result:
    stage = STAGES[state["stage"]]
    order = state["stages"]
    n = len(state["requests"])
    head = (
        f"次は「{stage.title}」です（{len(order)} 段階のうち {order.index(stage.key) + 1}、"
        f"依頼 {n} 件）。\n"
        "依頼のファイルを読み、答えを → の右のファイル（同じフォルダ）に書いてください。"
    )
    if n > 1:
        head += "依頼が多いときは、3 件ずつまとめてサブエージェントに任せると速く進みます（同時に 4 本まで）。"
    return Result(
        False,
        False,
        head + "\n" + _instructions(meeting_dir, state) + "\n" + _again(meeting_dir),
    )


def _raw_texts(data: dict) -> list[str]:
    """音声認識のままの文字。前に直していれば、直す前の文字。"""
    return [u.get("original_text", u["text"]) for u in data["utterances"]]


def _crosscheck_prompts(utterances, texts, names, cross) -> list[tuple[list[int], str]]:
    return [
        (indices, crosscheck.prompt(utterances, texts, names, cross, indices))
        for indices in by_time(utterances, crosscheck.CHUNK_SEC)
    ]


def _corrections_prompts(meeting_dir, utterances, texts, names, materials, words):
    lines = gemini.load(meeting_dir)
    return [
        (
            indices,
            minutes.corrections_prompt(utterances, names, materials, texts, indices, lines, words),
        )
        for indices in by_time(utterances, minutes.CHUNK_SEC)
    ]


def start(meeting_dir: Path) -> Result:
    """最初の段階の依頼を書く。"""
    manifest, data, utterances, names, materials = minutes.load(meeting_dir)
    if not utterances:
        raise HandoffError("発言録に発言がありません。")
    texts = _raw_texts(data)
    cross = data.get("cross_check", [])
    order = ([CROSSCHECK.key] if cross else []) + [CORRECTIONS.key, MINUTES.key]
    state = {"schema": SCHEMA, "stages": order, "stage": order[0], "texts": texts}
    if cross:
        state["cross_check"] = {"engines": [c["engine"] for c in cross]}
        prompts = _crosscheck_prompts(utterances, texts, names, cross)
    else:
        prompts = _corrections_prompts(
            meeting_dir, utterances, texts, names, materials, dictionary.load()
        )
    _write_requests(meeting_dir, state, prompts)
    return _announce(meeting_dir, state)


def _read_answer(path: Path, stage: Stage) -> dict | str:
    """答えを読む。読めなければ HandoffError（理由つき）。"""
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise HandoffError("空です")
    if stage is MINUTES:
        if "## " not in text:
            raise HandoffError("議事録の見出し（## 概要 など）がありません")
        return text
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise HandoffError("JSON がありません")
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise HandoffError(f"JSON を読めません（{e}）") from e
    key = "texts" if stage is CROSSCHECK else "corrections"
    expected = dict if stage is CROSSCHECK else list
    if not isinstance(value, dict) or not isinstance(value.get(key), expected):
        raise HandoffError(f"JSON に {key} がありません")
    return value


def _collect(meeting_dir: Path, state: dict, force: bool):
    """(答え, 足りない依頼, 読めない答えと理由)。force なら読めない答えは無いものとして進む。"""
    work = meeting_dir / WORK_DIR
    stage = STAGES[state["stage"]]
    answers, missing, bad = {}, [], []
    for r in state["requests"]:
        path = answer_path(work, r["name"], stage)
        if not path.exists():
            missing.append(r["name"])
            continue
        try:
            answers[r["name"]] = _read_answer(path, stage)
        except HandoffError as e:
            if not force or stage is MINUTES:
                bad.append((r["name"], str(e)))
    return answers, missing, bad


def _write_transcript(meeting_dir: Path, data: dict, texts, raw, corrections, names) -> None:
    """直した文字を発言録に当てる。直す前の文字は original_text に残す。"""
    for u, text, before in zip(data["utterances"], texts, raw, strict=True):
        u["text"] = text
        if text != before:
            u["original_text"] = before
        else:
            u.pop("original_text", None)
    data["corrections"] = [asdict(c) for c in corrections]
    (meeting_dir / TRANSCRIPT_JSON).write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    naming.apply(meeting_dir, names)


def _advance(meeting_dir: Path, state: dict, answers: dict) -> Result:
    manifest, data, utterances, names, materials = minutes.load(meeting_dir)
    if len(utterances) != len(state["texts"]):
        raise HandoffError("作業の途中で発言録が作り直されました。--restart で始め直してください。")
    stage = STAGES[state["stage"]]
    texts = list(state["texts"])
    words = dictionary.load()

    if stage is CROSSCHECK:
        for r in state["requests"]:
            if r["name"] in answers:
                texts = crosscheck.apply(texts, answers[r["name"]], r["indices"])
        raw = _raw_texts(data)
        state["cross_check"]["changed"] = sum(a != b for a, b in zip(texts, raw, strict=True))
        state.update(stage=CORRECTIONS.key, texts=texts)
        prompts = _corrections_prompts(meeting_dir, utterances, texts, names, materials, words)
        _write_requests(meeting_dir, state, prompts)
        return _announce(meeting_dir, state)

    if stage is CORRECTIONS:
        proposals = []
        for r in state["requests"]:
            if r["name"] in answers:
                found = answers[r["name"]]["corrections"]
                proposals += [p for p in found if isinstance(p, dict)]
        texts, corrections = minutes.apply_corrections(utterances, proposals, names, texts)
        raw = _raw_texts(data)
        _write_transcript(meeting_dir, data, texts, raw, corrections, names)
        cross = state.get("cross_check")
        cross_checked = (cross["engines"], cross["changed"], len(texts)) if cross else None
        (meeting_dir / minutes.CORRECTIONS_MD).write_text(
            minutes.render_corrections(manifest["title"], corrections, cross_checked),
            encoding="utf-8",
        )
        state.update(stage=MINUTES.key, texts=texts, corrected=len(corrections))
        prompt = minutes.minutes_prompt(utterances, names, materials, texts, words)
        _write_requests(meeting_dir, state, [(list(range(len(texts))), prompt)])
        return _announce(meeting_dir, state)

    # 議事録
    body = answers[state["requests"][0]["name"]]
    lines = body.splitlines()
    # 見出しの 1 行目（# 議事録: …）は、こちらで日時と参加者と一緒に書く
    while lines and (lines[0].startswith("# ") or not lines[0].strip()):
        lines.pop(0)
    cross = state.get("cross_check")
    merged = f"突き合わせで直した発言 {cross['changed']} 件、" if cross else ""
    footer = (
        f"\n\n---\n作成: Claude（ききくらべ スキル）。"
        f"{merged}文字起こしの修正 {state.get('corrected', 0)} か所（{minutes.CORRECTIONS_MD}）。\n"
    )
    path = meeting_dir / minutes.MINUTES_MD
    path.write_text(
        minutes.header(manifest, utterances, names) + "\n" + "\n".join(lines).strip() + footer,
        encoding="utf-8",
    )
    shutil.rmtree(meeting_dir / WORK_DIR, ignore_errors=True)
    return Result(True, False, f"議事録を書きました: {path}", path)


def step(meeting_dir: Path, restart: bool = False, force: bool = False) -> Result:
    """答えがそろっていれば取り込んで次の段階の依頼を書く。初めてなら最初の段階の依頼を書く。"""
    work = meeting_dir / WORK_DIR
    if restart:
        shutil.rmtree(work, ignore_errors=True)
    state = _read_state(work)
    if state is None:
        return start(meeting_dir)
    stage = STAGES[state["stage"]]
    answers, missing, bad = _collect(meeting_dir, state, force)
    if missing:
        message = (
            f"「{stage.title}」の答えが {len(state['requests'])} 件中 {len(missing)} 件まだありません。\n"
            + _instructions(meeting_dir, state, missing)
            + "\n"
            + _again(meeting_dir)
        )
        return Result(False, True, message)
    if bad:
        listed = "\n".join(f"- {answer_path(work, n, stage).name}: {why}" for n, why in bad)
        retry = "" if stage is MINUTES else "（読めない答えを使わずに進めるときは --force）"
        message = (
            f"読めない答えが {len(bad)} 件あります。依頼を読み直して、答えを書き直してください{retry}。\n"
            + listed
            + "\n"
            + _instructions(meeting_dir, state, [n for n, _ in bad])
            + "\n"
            + _again(meeting_dir)
        )
        return Result(False, True, message)
    return _advance(meeting_dir, state, answers)
