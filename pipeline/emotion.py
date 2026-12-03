"""감정 인식.

두 가지 백엔드:
  - prosody   : 화자 기준선 대비 운율 변화로 판단하는 규칙 기반 (가볍고 설명 가능, 기본값)
  - emotion2vec: 사전학습 음성 감정 인식 모델 (funasr 필요, GPU 권장)
그리고 번역 LLM이 텍스트에서 읽은 감정(text_emotion)과 융합할 수 있다.
"""
from __future__ import annotations

import numpy as np

from . import config

_e2v = None
_E2V_MAP = {"angry": "angry", "happy": "happy", "neutral": "neutral", "sad": "sad",
            "生气": "angry", "开心": "happy", "中立": "neutral", "难过": "sad"}


def from_prosody(d: dict) -> dict:
    """기준선 대비 변화량 d → 감정별 점수(합 1)."""
    p, v, e, r = d["pitch_st"], d["pitch_var"], d["energy_db"], d["rate"]
    s = {
        "happy": 0.9 * p + 1.2 * (v - 1) + 0.15 * e + 1.0 * (r - 1),
        "angry": 0.3 * p + 0.3 * (v - 1) + 0.35 * e + 0.5 * (r - 1) - 0.2 * max(0, p - 2),
        "sad": -0.8 * p - 1.0 * (v - 1) - 0.2 * e - 1.5 * (r - 1),
        "neutral": 1.2 - 0.25 * (abs(p) + abs(e) / 3 + 2 * abs(v - 1) + 2 * abs(r - 1)),
    }
    x = np.array([s[k] for k in config.EMOTIONS]) * 1.5
    x = np.exp(x - x.max())
    x /= x.sum()
    return {k: float(round(val, 3)) for k, val in zip(config.EMOTIONS, x)}


def load_e2v():
    """emotion2vec+ large: 여러 언어의 감정 음성 약 4만 시간으로 사전학습된 음성 감정 인식 모델."""
    global _e2v
    if _e2v is None:
        from funasr import AutoModel
        last = None
        for name, hub in (("emotion2vec/emotion2vec_plus_large", "hf"), ("iic/emotion2vec_plus_large", "hf"),
                          ("iic/emotion2vec_plus_large", "ms")):
            try:
                _e2v = AutoModel(model=name, hub=hub, disable_update=True)
                break
            except Exception as e:
                last = e
        if _e2v is None:
            raise RuntimeError(f"emotion2vec 로드 실패: {last}")
    return _e2v


def from_emotion2vec(y: np.ndarray, sr: int = 16000) -> dict:
    """9개 감정 확률 중 이 프로젝트의 4개 감정만 골라 다시 정규화."""
    res = load_e2v().generate(np.asarray(y, dtype=np.float32), granularity="utterance",
                              extract_embedding=False, disable_pbar=True)[0]
    scores = {k: 0.0 for k in config.EMOTIONS}
    for lab, sc in zip(res["labels"], res["scores"]):
        eng = lab.split("/")[-1].strip().lower()
        if eng in scores:
            scores[eng] += float(sc)
    tot = sum(scores.values()) or 1.0
    return {k: round(v / tot, 3) for k, v in scores.items()}


def mix(a: dict, b: dict, w_a: float) -> dict:
    return {k: round(w_a * a[k] + (1 - w_a) * b[k], 3) for k in a}


def fuse(acoustic: dict, text_emotion: str | None, w_text: float = 0.35) -> dict:
    """음성(운율) 점수 + 텍스트 감정 → 최종 점수."""
    if not text_emotion or text_emotion not in acoustic:
        return acoustic
    out = {k: (1 - w_text) * v + (w_text if k == text_emotion else 0.0) for k, v in acoustic.items()}
    return {k: round(v, 3) for k, v in out.items()}


def top(scores: dict) -> tuple[str, float]:
    k = max(scores, key=scores.get)
    return k, scores[k]


def classify(y: np.ndarray, prosody_delta: dict) -> dict:
    """prosody: 규칙 기반 / emotion2vec: 사전학습 모델 / hybrid: 둘을 가중 평균 (화자 기준선 정보 + 대규모 학습 지식)."""
    rules = from_prosody(prosody_delta)
    if config.EMOTION_BACKEND in ("emotion2vec", "hybrid"):
        try:
            e2v = from_emotion2vec(y)
            return e2v if config.EMOTION_BACKEND == "emotion2vec" else mix(e2v, rules, config.HYBRID_E2V_WEIGHT)
        except Exception as e:  # 모델이 없으면 규칙 기반으로 대체
            print("[emotion] emotion2vec 사용 불가 → prosody 사용:", e)
    return rules
