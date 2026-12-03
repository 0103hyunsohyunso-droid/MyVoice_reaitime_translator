"""XTTS와 무관한 화자 인증 모델로 목소리 유사도 재기 (평가 전용).

  wavlm : microsoft/wavlm-base-plus-sv
  ecapa : speechbrain/spkrec-ecapa-voxceleb  (사람 구별력이 더 좋아 주 지표. speechbrain 없으면 자동 제외)
"""
from __future__ import annotations

import numpy as np

from . import config

_m = {}


def wav16(y, sr) -> np.ndarray:
    """모노 · 16 kHz · 앞뒤 무음 제거."""
    import librosa
    y = np.asarray(y, np.float32)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    return librosa.effects.trim(y, top_db=35)[0]


def emb_wavlm(y16):
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector
    if "wavlm" not in _m:
        _m["wavlm"] = (AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv"),
                       WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(config.device()).eval())
    fe, m = _m["wavlm"]
    x = fe(y16, sampling_rate=16000, return_tensors="pt", padding=True).to(config.device())
    with torch.no_grad():
        return m(**x).embeddings[0].cpu().numpy()


def emb_ecapa(y16):
    import torch
    if "ecapa" not in _m:
        from speechbrain.inference.speaker import EncoderClassifier
        _m["ecapa"] = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                                     run_opts={"device": config.device()},
                                                     savedir=str(config.CACHE_DIR / "speechbrain" / "spkrec-ecapa-voxceleb"))
    with torch.no_grad():
        return _m["ecapa"].encode_batch(torch.tensor(y16)[None]).squeeze().cpu().numpy()


def verifiers() -> dict:
    """사용 가능한 검증 모델 {이름: 임베딩 함수}."""
    out = {"wavlm": emb_wavlm}
    try:
        import speechbrain  # noqa: F401
        out["ecapa"] = emb_ecapa
    except ImportError:
        print("[!] speechbrain 없음 → ECAPA 생략 (pip install speechbrain)")
    return out


def embed(y, sr, vs: dict) -> dict:
    """{검증 모델 이름: 길이 1로 정규화한 임베딩}."""
    y16 = wav16(y, sr)
    out = {}
    for k, f in vs.items():
        e = f(y16)
        out[k] = e / np.linalg.norm(e)
    return out
