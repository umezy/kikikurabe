"""声の特徴（話者の埋め込み）を人ごとに手元に保存し、次の会議で同じ人を当てる。

保存先は PC の中だけの置き場（ホームの .kikikurabe\\voices）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from meeting import models
from meeting.audio import SAMPLE_RATE

# 声の特徴を取るモデル。変えると保存済みの特徴と比べられなくなる
EMBEDDING_MODEL = "wespeaker-resnet34"
# これ以上似ていれば同じ人とみなす（コサイン類似度）。実際の会議で調整する
MATCH_THRESHOLD = 0.6
# 2 番目に似ている人とこれだけ差がなければ、自信が低いとして確認に回す
MATCH_MARGIN = 0.08
# 1 人分の特徴を取るのに使う発言の数と、最短の長さ
MAX_CLIPS = 8
MIN_CLIP_SEC = 1.0
# 話した時間の合計がこれより短い人の声は保存しない（1 秒の相づちだけだと、次の会議で人違いを起こす）
MIN_SAVE_SEC = 10.0
# 1 人あたり平均に使う会議の数。古い会議から外し、声や録音の環境の変化に追いつく
MAX_MEETINGS = 20


def voices_dir() -> Path:
    return models.models_dir().parent / "voices"


def normalized(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


@dataclass
class Profile:
    name: str
    # 会議ごとの特徴。キーは会議フォルダの名前。同じ会議を付け直しても二重に数えない
    samples: dict[str, np.ndarray]
    updated_at: str

    @property
    def embedding(self) -> np.ndarray:
        return normalized(np.mean(list(self.samples.values()), axis=0))

    @property
    def meetings(self) -> int:
        return len(self.samples)


class Store:
    def __init__(self, path: Path | None = None):
        self.path = path or voices_dir() / "profiles.json"
        self.profiles: dict[str, Profile] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("model") == EMBEDDING_MODEL:
                for p in data["profiles"]:
                    samples = {k: normalized(v) for k, v in p["meetings"].items()}
                    self.profiles[p["name"]] = Profile(p["name"], samples, p["updated_at"])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": EMBEDDING_MODEL,
            "profiles": [
                {
                    "name": p.name,
                    "updated_at": p.updated_at,
                    "meetings": {k: [round(float(x), 6) for x in v] for k, v in p.samples.items()},
                }
                for p in sorted(self.profiles.values(), key=lambda p: p.name)
            ],
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def add(self, name: str, embedding: np.ndarray, meeting: str) -> None:
        """会議 1 回分の特徴を足す。同じ会議の分がすでにあれば置き換える。"""
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        old = self.profiles.get(name)
        samples = dict(old.samples) if old else {}
        samples.pop(meeting, None)
        samples[meeting] = normalized(embedding)
        while len(samples) > MAX_MEETINGS:
            samples.pop(next(iter(samples)))
        self.profiles[name] = Profile(name, samples, now)

    def forget_meeting(self, meeting: str) -> None:
        """その会議から取った特徴を、全員から外す。その会議の分しか無い人は消す。"""
        for name in list(self.profiles):
            p = self.profiles[name]
            if meeting in p.samples:
                rest = {k: v for k, v in p.samples.items() if k != meeting}
                if rest:
                    self.profiles[name] = Profile(name, rest, p.updated_at)
                else:
                    del self.profiles[name]

    def remove(self, name: str) -> bool:
        return self.profiles.pop(name, None) is not None

    def match(self, embedding: np.ndarray) -> tuple[str | None, float, bool]:
        """いちばん似ている人、その類似度、自信があるか。"""
        scores = sorted(
            ((float(normalized(embedding) @ p.embedding), p.name) for p in self.profiles.values()),
            reverse=True,
        )
        if not scores:
            return None, 0.0, False
        best, name = scores[0]
        second = scores[1][0] if len(scores) > 1 else -1.0
        confident = best >= MATCH_THRESHOLD and best - second >= MATCH_MARGIN
        return name, best, confident


class Extractor:
    """sherpa-onnx で声の特徴を取る。"""

    def __init__(self, threads: int):
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(models.ensure(EMBEDDING_MODEL)), num_threads=threads
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def embed(self, samples: np.ndarray) -> np.ndarray:
        stream = self._extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()
        return normalized(self._extractor.compute(stream))


def clips_for(utterances, speaker: str) -> list[tuple[float, float]]:
    """その人の発言のうち、長いものから最大 MAX_CLIPS 個の (開始, 終わり)。"""
    spans = [(u.start, u.end) for u in utterances if u.speaker == speaker]
    spans = [s for s in spans if s[1] - s[0] >= MIN_CLIP_SEC]
    return sorted(spans, key=lambda s: s[1] - s[0], reverse=True)[:MAX_CLIPS]


def speech_seconds(utterances, speaker: str) -> float:
    """声の特徴を取る発言（clips_for）の長さの合計。"""
    return sum(end - start for start, end in clips_for(utterances, speaker))


def speaker_embedding(
    extractor, samples: np.ndarray, spans: list[tuple[float, float]], offset: float
) -> np.ndarray | None:
    """発言ごとに特徴を取り、平均する。offset は録音の中の時刻 = 会議の時刻 − offset のずれ。"""
    vectors = []
    for start, end in spans:
        a = max(0, int((start - offset) * SAMPLE_RATE))
        b = min(samples.size, int((end - offset) * SAMPLE_RATE))
        if b - a >= MIN_CLIP_SEC * SAMPLE_RATE:
            vectors.append(extractor.embed(samples[a:b]))
    if not vectors:
        return None
    return normalized(np.mean(vectors, axis=0))
