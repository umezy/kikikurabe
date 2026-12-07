"""話者分けのエンジン。候補を同じ形で呼べるようにそろえる。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from meeting import models
from meeting.asr import Segment


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str


# 仮の既定。1-2 の比較で決まったら差し替える
DEFAULT_DIARIZER = "sherpa-wespeaker"


class Diarizer(Protocol):
    name: str
    description: str

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def diarize(self, samples: np.ndarray, num_speakers: int | None = None) -> list[Turn]: ...


class SherpaDiarizer:
    """sherpa-onnx の話者分け。区切りは pyannote segmentation-3.0、声の特徴は埋め込みモデルで比べる。"""

    def __init__(self, name: str, embedding: str, description: str, threads: int):
        self.name = name
        self.embedding = embedding
        self.description = description
        self.threads = threads
        self._paths = None

    def load(self) -> None:
        segmentation = models.ensure("pyannote-segmentation-3.0") / "model.onnx"
        self._paths = (segmentation, models.ensure(self.embedding))

    def unload(self) -> None:
        # モデルは diarize() の中で読み込んで、終われば手放している
        pass

    def diarize(self, samples: np.ndarray, num_speakers: int | None = None) -> list[Turn]:
        import sherpa_onnx

        assert self._paths is not None, "load() を先に呼ぶ"
        segmentation, embedding = self._paths
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(segmentation)
                ),
                num_threads=self.threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(embedding), num_threads=self.threads
            ),
            # 人数が分からないときは、声の近さのしきい値でまとめる
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_speakers or -1, threshold=0.5
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        sd = sherpa_onnx.OfflineSpeakerDiarization(config)
        result = sd.process(samples).sort_by_start_time()
        return [Turn(r.start, r.end, f"話者{r.speaker + 1}") for r in result]


def assign_speakers(segments: list[Segment], turns: list[Turn]) -> list[str | None]:
    """発言の区切りごとに、重なりがいちばん長い話者を選ぶ。どの話者とも重ならなければ None。"""
    speakers = []
    for seg in segments:
        overlap: dict[str, float] = {}
        for turn in turns:
            o = min(seg.end, turn.end) - max(seg.start, turn.start)
            if o > 0:
                overlap[turn.speaker] = overlap.get(turn.speaker, 0.0) + o
        speakers.append(max(overlap, key=overlap.__getitem__) if overlap else None)
    return speakers


def diarizers(threads: int) -> dict[str, Diarizer]:
    """比べる候補。キーは `meeting bench --diarization` で指定する名前。"""
    candidates: list[Diarizer] = [
        SherpaDiarizer(
            "sherpa-eres2net",
            "eres2net",
            "sherpa-onnx（segmentation-3.0 ＋ 3D-Speaker ERes2Net）",
            threads,
        ),
        SherpaDiarizer(
            "sherpa-wespeaker",
            "wespeaker-resnet34",
            "sherpa-onnx（segmentation-3.0 ＋ WeSpeaker ResNet34）",
            threads,
        ),
    ]
    return {d.name: d for d in candidates}
