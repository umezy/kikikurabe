"""文字起こしのエンジン。候補を同じ形で呼べるようにそろえる。"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from meeting import models
from meeting.audio import SAMPLE_RATE
from meeting.text import normalize

# 発言録の元にするモデル。単語の時刻を出せるので、話者の切り替わりで発言を分けられる
DEFAULT_ENGINE = "parakeet-ja"
# 同じ録音をこれらでも文字にし、Claude に突き合わせてもらう（docs/asr-comparison.md）
DEFAULT_CROSS_CHECK = ("qwen3-asr-1.7b", "qwen3-asr")
# 急ぐとき（`meeting process --quick`）の突き合わせ。1.7B を省くと 1 時間の会議で 25 分ほど短くなる
QUICK_CROSS_CHECK = ("qwen3-asr",)

# 1 時間の会議を文字にするのにかかる分の目安（Ryzen 9 7940HS、CPU 8 スレッド。docs/asr-comparison.md）
MINUTES_PER_HOUR = {
    "parakeet-ja": 2,
    "reazonspeech-k2": 1,
    "qwen3-asr": 9,
    "qwen3-asr-1.7b": 25,
    "whisper-turbo": 17,
    "kotoba-v2": 16,
    "ruby-asr-1.7b": 41,
}
# 文字起こしのほか（話者分け・画面の読み取り・名前付け）にかかる分の目安
OTHER_MINUTES_PER_HOUR = 8


def estimate_minutes(duration_sec: float, engine: str, cross_check) -> int:
    """処理にかかる分の見込み。知らないモデルは 1.7B と同じくらいとみる。"""
    per_hour = OTHER_MINUTES_PER_HOUR + sum(
        MINUTES_PER_HOUR.get(name, MINUTES_PER_HOUR["qwen3-asr-1.7b"])
        for name in [engine, *cross_check]
    )
    return max(1, round(per_hour * duration_sec / 3600))


@dataclass(frozen=True)
class Word:
    """単語（日本語では 1〜数文字）ごとの時刻。実名や資料と突き合わせるのに使う。"""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    # 単語ごとの時刻を出せないモデルでは空
    words: tuple[Word, ...] = ()


ProgressFn = Callable[[float], None]


def _no_progress(done_sec: float) -> None:
    pass


class Engine(Protocol):
    name: str
    description: str

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def transcribe(
        self, samples: np.ndarray, progress: ProgressFn = _no_progress
    ) -> list[Segment]: ...


class FasterWhisper:
    """faster-whisper（CTranslate2）で動く Whisper 系のモデル。CPU では int8 で動かす。"""

    def __init__(self, name: str, model: str, description: str, threads: int, **options):
        self.name = name
        # models.HF_MODELS の名前
        self.model = model
        self.description = description
        self.threads = threads
        self.options = options
        self._model = None

    def load(self) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            str(models.ensure_hf(self.model)),
            device="cpu",
            compute_type="int8",
            cpu_threads=self.threads,
        )

    def unload(self) -> None:
        self._model = None

    def transcribe(self, samples: np.ndarray, progress: ProgressFn = _no_progress) -> list[Segment]:
        assert self._model is not None, "load() を先に呼ぶ"
        options = {"word_timestamps": True, **self.options}
        segments, _info = self._model.transcribe(samples, language="ja", vad_filter=True, **options)
        result = []
        for s in segments:
            progress(s.end)
            if s.text.strip():
                words = tuple(Word(w.start, w.end, w.word) for w in s.words or ())
                result.append(Segment(s.start, s.end, s.text.strip(), words))
        return plausible(result, samples.size / SAMPLE_RATE)


# 1 秒に話せる文字数の上限の目安。これを大きく超える区切りは、録音に無い文とみなす
MAX_CHARS_PER_SEC = 25


def plausible(segments: list[Segment], total_sec: float) -> list[Segment]:
    """Whisper が作った、録音に無い文を捨てる。

    Whisper は終わりの無音で文を作ることがある。その区切りは、時刻が録音の長さを超えるか、
    単語の時刻が録音の終わりに詰め込まれて、長さの割に文字が多すぎる。
    """
    result = []
    for s in segments:
        if s.start >= total_sec:
            continue
        end = min(s.end, total_sec)
        if len(normalize(s.text)) > MAX_CHARS_PER_SEC * (end - s.start) + 4:
            continue
        words = tuple(
            Word(w.start, min(w.end, total_sec), w.text) for w in s.words if w.start < total_sec
        )
        result.append(Segment(s.start, end, s.text, words))
    return result


class SherpaOffline:
    """sherpa-onnx で動くモデル。長い音声は扱えないので、無音で区切ってから渡す。"""

    # 区切りの最大の長さ。どのモデルも 30 秒までなので、それより短くする
    MAX_SPEECH_SEC = 20.0

    def __init__(self, name: str, description: str, threads: int, build):
        self.name = name
        self.description = description
        self.threads = threads
        self._build = build
        self._recognizer = None
        self._vad_model = None

    def load(self) -> None:
        self._recognizer = self._build(self.threads)
        self._vad_model = models.ensure("silero-vad")

    def unload(self) -> None:
        self._recognizer = None

    def transcribe(self, samples: np.ndarray, progress: ProgressFn = _no_progress) -> list[Segment]:
        assert self._recognizer is not None, "load() を先に呼ぶ"
        pieces = speech_pieces(samples, self._vad_model, self.MAX_SPEECH_SEC)
        result = []
        # 区切りは 1 つずつ渡す。まとめて渡すと、長さをそろえる詰め物のせいで遅くなり、
        # メモリも増え（32 個で 7GB 超）、文字も変わった（本物の会議の 10 分で測定）
        for start, piece in pieces:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, piece)
            self._recognizer.decode_stream(stream)
            end = start + piece.size / SAMPLE_RATE
            text = _MARKS.sub("", stream.result.text).strip()
            if text:
                result.append(Segment(start, end, text, _token_words(stream.result, start, end)))
            progress(end)
        return result


# Qwen3-ASR 1.7B の書き出しでは、言語の印（language Japanese<asr_text>）や特別なトークンが文字に残る
_MARKS = re.compile(r"(?:language\s*[A-Za-z]*\s*)?<\s*/?\s*asr_text\s*>|<\|[^|<>]*\|>")


class QwenAsrTorch:
    """qwen-asr（PyTorch）で CPU で動かす Qwen3-ASR 系のモデル。sherpa-onnx 用の書き出しが無いもの。

    重さは bfloat16 のまま使う（Ryzen 7040 系は bfloat16 の計算に対応している）。
    """

    MAX_SPEECH_SEC = 20.0
    # 長さの近い区切りを何個まとめて渡すか。CPU でも、まとめると文字を出す速さが上がる
    BATCH = 8

    def __init__(self, name: str, model: str, subfolder: str, description: str, threads: int):
        self.name = name
        self.description = description
        self.threads = threads
        self._model_name = model
        self._subfolder = subfolder
        self._model = None
        self._vad_model = None

    def load(self) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        torch.set_num_threads(self.threads)
        folder = models.ensure_hf(self._model_name) / self._subfolder
        self._model = Qwen3ASRModel.from_pretrained(
            str(folder),
            dtype=torch.bfloat16,
            device_map="cpu",
            max_inference_batch_size=self.BATCH,
            max_new_tokens=512,
        )
        self._vad_model = models.ensure("silero-vad")

    def unload(self) -> None:
        self._model = None

    def transcribe(self, samples: np.ndarray, progress: ProgressFn = _no_progress) -> list[Segment]:
        assert self._model is not None, "load() を先に呼ぶ"
        pieces = speech_pieces(samples, self._vad_model, self.MAX_SPEECH_SEC)
        # 長さの近いものをまとめると、そろえるための詰め物が少なくて済む
        order = sorted(range(len(pieces)), key=lambda i: pieces[i][1].size)
        texts: dict[int, str] = {}
        done = 0.0
        for k in range(0, len(order), self.BATCH):
            batch = order[k : k + self.BATCH]
            results = self._model.transcribe(
                audio=[(pieces[i][1], SAMPLE_RATE) for i in batch], language="Japanese"
            )
            for i, r in zip(batch, results, strict=True):
                texts[i] = _RUBY.sub("", _MARKS.sub("", r.text)).strip()
                done += pieces[i][1].size / SAMPLE_RATE
            progress(done)
        result = []
        for i, (start, piece) in enumerate(pieces):
            if texts[i]:
                result.append(Segment(start, start + piece.size / SAMPLE_RATE, texts[i]))
        return result


# Ruby-ASR は漢字の後に読みを「年間[ねんかん]」の形で付けるので、読みを除く
_RUBY = re.compile(r"\[[^\[\]]*\]")


def _token_words(result, start: float, end: float) -> tuple[Word, ...]:
    """sherpa-onnx のトークンごとの開始時刻を、単語の時刻にする。終わりは次のトークンの開始。"""
    tokens, times = list(result.tokens), list(result.timestamps)
    if not times or len(times) != len(tokens):
        return ()
    ends = times[1:] + [end - start]
    return tuple(
        Word(start + t, start + e, tok)
        for tok, t, e in zip(tokens, times, ends, strict=True)
        if tok.strip()
    )


# VAD は話し始めを少し遅れて見つけるので、前後に余白を足して語頭が欠けないようにする
PAD_SEC = 0.4


def speech_pieces(
    samples: np.ndarray, vad_model, max_speech_sec: float
) -> list[tuple[float, np.ndarray]]:
    """Silero VAD で声のある部分を切り出す。(開始秒, 音声) の並び。"""
    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(vad_model)
    config.silero_vad.min_silence_duration = 0.3
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = max_speech_sec
    config.sample_rate = SAMPLE_RATE
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=max_speech_sec * 3)
    window = config.silero_vad.window_size

    pad = int(PAD_SEC * SAMPLE_RATE)
    pieces = []

    def drain():
        while not vad.empty():
            seg = vad.front
            begin = max(0, seg.start - pad)
            end = min(samples.size, seg.start + len(seg.samples) + pad)
            pieces.append((begin / SAMPLE_RATE, samples[begin:end]))
            vad.pop()

    for i in range(0, samples.size, window):
        vad.accept_waveform(samples[i : i + window])
        drain()
    vad.flush()
    drain()
    return pieces


def _reazonspeech(threads: int):
    import sherpa_onnx

    d = models.ensure("reazonspeech-k2-v2")
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(d / "encoder-epoch-99-avg-1.int8.onnx"),
        # sherpa-onnx の例にならい、デコーダーだけは int8 にしない
        decoder=str(d / "decoder-epoch-99-avg-1.onnx"),
        joiner=str(d / "joiner-epoch-99-avg-1.int8.onnx"),
        tokens=str(d / "tokens.txt"),
        num_threads=threads,
        sample_rate=SAMPLE_RATE,
        decoding_method="greedy_search",
    )


def _parakeet(threads: int):
    import sherpa_onnx

    d = models.ensure("parakeet-ja")
    return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(d / "model.int8.onnx"),
        tokens=str(d / "tokens.txt"),
        num_threads=threads,
        sample_rate=SAMPLE_RATE,
    )


def _qwen3_asr(d: Path, threads: int, hotwords: Sequence[str] = ()):
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(d / "conv_frontend.onnx"),
        encoder=str(d / "encoder.int8.onnx"),
        decoder=str(d / "decoder.int8.onnx"),
        tokenizer=str(d / "tokenizer"),
        num_threads=threads,
        sample_rate=SAMPLE_RATE,
        # 書き出せる長さ（音声と文字で 512）いっぱいまで文字を出させる。
        # 既定の 128 では、早口の 20 秒の区切りの終わりが切れることがある
        max_new_tokens=512,
        # 聞き取ってほしい人名・用語（カンマ区切り）
        hotwords=",".join(hotwords),
    )


def engines(threads: int, hotwords: Sequence[str] = ()) -> dict[str, Engine]:
    """比べる候補。キーは `meeting bench --asr` で指定する名前。

    hotwords は聞き取ってほしい人名・用語。仕組みのあるモデル（Qwen3-ASR・Whisper 系）にだけ渡す。
    """
    whisper_hotwords = {"hotwords": " ".join(hotwords)} if hotwords else {}
    candidates: list[Engine] = [
        FasterWhisper(
            "whisper-turbo",
            "whisper-large-v3-turbo",
            "Whisper large-v3-turbo（faster-whisper、int8）",
            threads,
            beam_size=5,
            **whisper_hotwords,
        ),
        FasterWhisper(
            "kotoba-v2",
            "kotoba-whisper-v2.0",
            "kotoba-whisper v2.0（faster-whisper、int8）",
            threads,
            beam_size=5,
            # モデルカードの勧め: 15 秒ずつ区切り、前の文を条件にしない
            chunk_length=15,
            condition_on_previous_text=False,
            # 単語の時刻を求めると Windows でプロセスごと落ちる（アクセス違反）ので、区切りの時刻だけにする
            word_timestamps=False,
            **whisper_hotwords,
        ),
        SherpaOffline(
            "reazonspeech-k2", "ReazonSpeech k2-v2（sherpa-onnx、int8）", threads, _reazonspeech
        ),
        SherpaOffline(
            "parakeet-ja",
            "NVIDIA Parakeet TDT-CTC 0.6B 日本語（sherpa-onnx、int8）",
            threads,
            _parakeet,
        ),
        SherpaOffline(
            "qwen3-asr",
            "Qwen3-ASR 0.6B（sherpa-onnx、int8）",
            threads,
            lambda t: _qwen3_asr(models.ensure("qwen3-asr-0.6b"), t, hotwords),
        ),
        SherpaOffline(
            "qwen3-asr-1.7b",
            "Qwen3-ASR 1.7B（sherpa-onnx、int8）",
            threads,
            lambda t: _qwen3_asr(models.ensure_hf("qwen3-asr-1.7b"), t, hotwords),
        ),
        # PyTorch と qwen-asr が要る（`pip install -e ".[torch-asr]"`）
        QwenAsrTorch(
            "ruby-asr-1.7b",
            "ruby-asr-1.7b",
            "subtitle",
            "Ruby-ASR 1.7B 字幕版（qwen-asr、PyTorch、bfloat16）",
            threads,
        ),
    ]
    return {e.name: e for e in candidates}
