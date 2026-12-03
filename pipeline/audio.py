"""오디오 파일 읽기 공통 함수."""
from __future__ import annotations

import subprocess
import tempfile

import numpy as np


def load(path, sr: int = 16000) -> np.ndarray:
    """wav·m4a·mp3 등 어떤 형식이든 모노 float32로 읽기. librosa가 못 읽으면 ffmpeg로 변환해서 읽는다."""
    import librosa
    try:
        return librosa.load(path, sr=sr, mono=True)[0]
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav") as t:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1",
                            "-ar", str(sr), t.name], check=True)
            return librosa.load(t.name, sr=sr)[0]
