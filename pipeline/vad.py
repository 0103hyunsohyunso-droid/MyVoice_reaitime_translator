"""스트리밍 발화 구간 검출(VAD).

마이크에서 들어오는 PCM을 계속 받아, 말이 끝났다고 판단되면 그 발화 하나를 돌려준다.
Silero VAD(pip install silero-vad)가 있으면 사용하고, 없으면 적응형 에너지 기반으로 동작한다.
"""
from __future__ import annotations

import numpy as np

from . import config


class _Silero:
    def __init__(self):
        from silero_vad import load_silero_vad
        import torch
        self.torch = torch
        self.model = load_silero_vad()
        self.win = 512  # 32 ms @16k

    def prob(self, frame: np.ndarray) -> float:
        return float(self.model(self.torch.from_numpy(frame[-self.win:].copy()), 16000).item())


class Segmenter:
    def __init__(self, sr: int = config.SAMPLE_RATE, use_silero: bool = True):
        self.sr = sr
        self.frame = int(sr * config.VAD_FRAME_MS / 1000)
        self.silero = None
        if use_silero:
            try:
                self.silero = _Silero()
                self.frame = self.silero.win
            except Exception:
                self.silero = None
        self.buf = np.zeros(0, np.float32)
        self.speech: list[np.ndarray] = []
        self.pre: list[np.ndarray] = []      # 발화 시작 직전 300ms 보존
        self.in_speech = False
        self.silence_ms = 0.0
        self.noise_db = -60.0
        self.level_db = -90.0                # 화면 레벨미터용

    def _is_speech(self, f: np.ndarray) -> bool:
        db = 20 * np.log10(np.sqrt(np.mean(f ** 2)) + 1e-9)
        self.level_db = db
        if self.silero is not None:
            return self.silero.prob(f) > 0.5
        if not self.in_speech:  # 잡음 바닥을 천천히 추적
            self.noise_db = 0.95 * self.noise_db + 0.05 * db
        return db > max(self.noise_db + 12, -50)

    def push(self, pcm: np.ndarray) -> list[np.ndarray]:
        """PCM(float32, -1~1) 추가 → 완성된 발화 목록 반환."""
        out = []
        self.buf = np.concatenate([self.buf, pcm.astype(np.float32)])
        fms = 1000 * self.frame / self.sr
        while len(self.buf) >= self.frame:
            f, self.buf = self.buf[:self.frame], self.buf[self.frame:]
            sp = self._is_speech(f)
            if self.in_speech:
                self.speech.append(f)
                self.silence_ms = 0 if sp else self.silence_ms + fms
                dur = len(self.speech) * fms
                if self.silence_ms >= config.VAD_SILENCE_END_MS or dur >= config.VAD_MAX_SPEECH_S * 1000:
                    seg = np.concatenate(self.speech)
                    voiced_ms = dur - self.silence_ms
                    if voiced_ms >= config.VAD_MIN_SPEECH_MS:
                        out.append(seg)
                    self.in_speech, self.speech, self.silence_ms = False, [], 0
            elif sp:
                self.in_speech = True
                self.speech = list(self.pre) + [f]
                self.pre = []
            else:
                self.pre = (self.pre + [f])[-max(1, int(300 / fms)):]
        return out

    def flush(self) -> np.ndarray | None:
        if self.in_speech and self.speech:
            seg = np.concatenate(self.speech)
            self.in_speech, self.speech = False, []
            return seg
        return None
