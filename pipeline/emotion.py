"""감정 인식.

두 가지 백엔드:
  - prosody   : 화자 기준선 대비 운율 변화로 판단하는 규칙 기반 (가볍고 설명 가능, 기본값)
  - emotion2vec: 사전학습 음성 감정 인식 모델 (funasr 필요, GPU 권장)
그리고 번역 LLM이 '문장 뜻 + 앞서 한 말'에서 읽은 감정(text_scores)과 융합한다 (fuse).

융합 원칙 (2026-12-05 사용자 요청: 목소리보다 문장·문맥에 훨씬 더 무게)
  · 문장이 감정을 분명히 말하면("떨어졌어", "드디어 붙었어!") 문장을 최대 W_TEXT_MAX(80%)까지 믿는다.
  · 문장이 밋밋하면("회의는 세 시예요") 목소리와 문장을 거의 반반(W_TEXT_MIN 45%)으로 본다.
    목소리가 아주 확실할 때(약 0.9 이상)만 밋밋한 문장을 이긴다:
    w_text = W_TEXT_MIN + (W_TEXT_MAX − W_TEXT_MIN) × (1 − 문장의 평온 확률)
  · 문장 점수가 없으면(로컬 번역 등) 간단한 한국어 감정 단어(text_cues)로 대신하고, 그것도 없으면 목소리만.
  왜 45%·80% (이현서 감정 녹음 60개, 문장 점수는 Gemini, 한 사람 자료라 참고용):
    목소리만 56.7% · 예전(문장 35% 고정) 75.0% · 20~80% 73.3% · 45~80% 78.3% (감정 문장 39/40).
    이 사람의 평온한 목소리를 음성 모델이 '슬픔 0.5~0.8'로 읽어서(평온 15개 중 슬픔 판정 다수),
    평온과 슬픔은 사실상 문장만 구별할 수 있었다. 문장 비중을 45% 아래로 내리면 평온 문장이 슬픔으로 바뀐다.
"""
from __future__ import annotations

import os
import re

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


W_TEXT_MAX = float(os.getenv("MYVOICE_EMO_W_TEXT_MAX", "0.8"))   # 문장이 감정을 분명히 말할 때 문장 비중
W_TEXT_MIN = float(os.getenv("MYVOICE_EMO_W_TEXT_MIN", "0.45"))  # 문장이 밋밋할 때 문장 비중


def text_weight(text_scores: dict) -> float:
    """문장 점수의 비중: 문장이 감정을 담을수록(평온 확률이 낮을수록) 커진다."""
    return round(W_TEXT_MIN + (W_TEXT_MAX - W_TEXT_MIN) * (1.0 - float(text_scores.get("neutral", 0.0))), 3)


# 로컬 번역처럼 LLM 점수가 없을 때만 쓰는 거친 대비책 (한국어 감정 단어 몇 개)
_CUES = {
    "happy": r"기쁘|기뻐|좋아|좋다|좋네|신나|신난|행복|최고|대박|합격|붙었|축하|고마워|감사|설레|기대돼|하하|ㅋㅋ|ㅎㅎ|재밌",
    "sad": r"슬프|슬퍼|우울|속상|힘들|아쉽|아쉬워|떨어졌|눈물|울었|외로|그립|보고 싶|죽었|돌아가셨|미안해|서운",
    "angry": r"화나|화가|짜증|열받|어이없|말이 안|왜 아직|몇 번이나|당장|그만해|싫어|미치겠|빡치|답답",
}


def text_cues(text: str, context: list[str] | None = None) -> dict | None:
    """감정 단어로 고른 대략의 문장 점수. 단어가 없으면 None (= 문장 정보 없음)."""
    hits = {k: len(re.findall(p, text)) + 0.5 * sum(len(re.findall(p, c)) for c in (context or [])[-2:])
            for k, p in _CUES.items()}
    tot = sum(hits.values())
    if tot == 0:
        return None
    s = {k: 0.7 * hits.get(k, 0) / tot for k in config.EMOTIONS}
    s["neutral"] = 0.3
    return {k: round(v, 3) for k, v in s.items()}


def fuse(acoustic: dict, text_emotion: str | None = None, w_text: float | None = None,
         text_scores: dict | None = None) -> dict:
    """음성 점수 + 문장(문맥) 점수 → 최종 점수.
    text_scores(확률)가 있으면 그것을, 없으면 text_emotion(감정 하나)을 확률 1 로 본다.
    w_text 를 안 주면 text_weight() 로 정한다 (문장이 감정을 담을수록 문장을 더 믿음)."""
    if text_scores is None and text_emotion in acoustic:
        text_scores = {k: 1.0 if k == text_emotion else 0.0 for k in acoustic}
    if not text_scores:
        return acoustic
    w = text_weight(text_scores) if w_text is None else w_text
    out = {k: (1 - w) * acoustic[k] + w * text_scores.get(k, 0.0) for k in acoustic}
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
