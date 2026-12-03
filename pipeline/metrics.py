"""정량 평가 지표 (포스터의 핵심 평가 지표).

1) 화자 유사도 (Speaker Similarity): 등록 음색 벡터 vs 합성 음성 음색 벡터의 코사인 유사도
2) 감정 전달 정확도 (Emotion Fidelity): 입력 감정 == 출력 음성에서 다시 인식한 감정
3) 추론 지연 시간 (Inference Latency): 단계별 ms
"""
from __future__ import annotations

import tempfile

import numpy as np
import soundfile as sf

from . import config, emotion
from . import prosody as P


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a), np.ravel(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def speaker_similarity(wav: np.ndarray, ref_spk: np.ndarray, sr: int = config.TTS_SAMPLE_RATE) -> float:
    """XTTS 화자 인코더로 합성음의 음색 벡터를 뽑아 등록 벡터와 비교.
    주의: 합성에 쓴 것과 같은 인코더라 점수가 후하게 나올 수 있다 →
    보고서에는 독립 모델(예: speechbrain ECAPA)로 잰 값을 함께 쓰는 것을 권장."""
    from . import tts
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, wav, sr)
        _, spk = tts.conditioning_from_files([f.name])
    return cosine(spk, ref_spk)


def output_emotion(wav: np.ndarray, text: str, en_base: dict | None,
                   sr: int = config.TTS_SAMPLE_RATE) -> dict | None:
    """합성된 영어 음성의 감정을 다시 인식 (영어 중립 기준선 대비)."""
    import librosa
    if not en_base:
        return None
    y16 = librosa.resample(wav, orig_sr=sr, target_sr=config.SAMPLE_RATE)
    p = P.extract(y16, text=text, lang="en")
    if config.EMOTION_BACKEND == "emotion2vec":
        try:
            return emotion.from_emotion2vec(y16)
        except Exception:
            pass
    return emotion.from_prosody(P.delta(p, en_base))


class Tracker:
    """세션 동안 지표를 누적해 요약."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, row: dict):
        self.rows.append(row)

    def summary(self) -> dict:
        if not self.rows:
            return {}
        sims = [r["speaker_similarity"] for r in self.rows if r.get("speaker_similarity") is not None]
        emo = [r for r in self.rows if r.get("out_emotion")]
        lat = [r["timings"].get("first_audio_ms") or r["timings"]["total_ms"] for r in self.rows]
        return {
            "n": len(self.rows),
            "speaker_similarity_mean": round(float(np.mean(sims)), 3) if sims else None,
            "emotion_fidelity": round(sum(r["emotion"] == r["out_emotion"] for r in emo) / len(emo), 3) if emo else None,
            "latency_ms_mean": round(float(np.mean(lat))),
            "latency_ms_p90": round(float(np.percentile(lat, 90))),
        }
