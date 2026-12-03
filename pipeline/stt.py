"""음성 → 텍스트 (S2T). faster-whisper 사용 (OpenAI Whisper의 고속 구현)."""
from __future__ import annotations

import ctypes
import glob
import os
import site
import sys

import numpy as np

from . import config

_model = None


def _preload_cuda_libs():
    """faster-whisper(CTranslate2)는 CUDA 12용 cuBLAS/cuDNN이 필요하다.
    시스템 CUDA 버전이 다르면(예: Colab) pip 패키지(nvidia-cublas-cu12, nvidia-cudnn-cu12)의
    라이브러리를 직접 먼저 불러와 둔다. 가상환경에서는 시스템 쪽 site-packages 도 함께 찾는다."""
    roots = list(dict.fromkeys(site.getsitepackages() + [site.getusersitepackages()] +
                               [p for p in sys.path if p.endswith(("site-packages", "dist-packages"))]))
    for pat in ("nvidia/cublas/lib/libcublasLt.so.12", "nvidia/cublas/lib/libcublas.so.12",
                "nvidia/cudnn/lib/libcudnn*.so.9"):
        for r in roots:
            for p in sorted(glob.glob(os.path.join(r, pat))):
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _make(dev):
    from faster_whisper import WhisperModel
    return WhisperModel(config.WHISPER_MODEL, device=dev,
                        compute_type="float16" if dev == "cuda" else "int8")


def load():
    global _model
    if _model is None:
        dev = config.device()
        if dev == "cuda":
            _preload_cuda_libs()
            try:
                m = _make("cuda")
                list(m.transcribe(np.zeros(16000, np.float32), language="ko")[0])  # GPU 동작 확인 (실제 인코딩 실행)
                _model = m
                return _model
            except Exception as e:  # CUDA 라이브러리 문제 → CPU로라도 동작
                print("[stt] GPU 사용 실패, CPU로 전환:", e)
        _model = _make("cpu")
    return _model


def transcribe(y: np.ndarray, lang: str = config.SRC_LANG) -> str:
    segs, _ = load().transcribe(
        np.asarray(y, dtype=np.float32), language=lang, beam_size=1,
        vad_filter=False, condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segs).strip()
