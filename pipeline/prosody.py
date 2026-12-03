"""비언어적(운율) 특징 추출 — 이 프로젝트의 핵심 연구 모듈.

입력: 16 kHz mono float32 음성
출력: 피치(F0)·음량·말 속도 통계, 그리고 화자 기준선 대비 변화량
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from . import config

F0_MIN, F0_MAX = 65.0, 500.0
FRAME = 1024
HOP = 160  # 10 ms @16k


@dataclass
class Prosody:
    duration_s: float          # 실제 발화 길이(앞뒤 무음 제외)
    f0_mean_st: float          # 평균 피치 (반음, 기준 55 Hz)
    f0_std_st: float           # 피치 변동폭 (억양의 생동감)
    f0_range_st: float         # 5~95 퍼센타일 범위
    f0_mean_hz: float
    energy_db: float           # 평균 음량 (dBFS)
    energy_std_db: float
    voiced_ratio: float        # 유성음 비율
    speech_rate: float | None  # 초당 음절 수 (텍스트가 있을 때)

    def to_dict(self):
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def hz_to_st(hz):
    return 12.0 * np.log2(np.asarray(hz) / 55.0)


def count_syllables(text: str, lang: str = "ko") -> int:
    if not text:
        return 0
    hangul = len(re.findall(r"[가-힣]", text))
    if hangul:
        return hangul  # 한글은 한 글자 = 한 음절
    # 영어 근사: 모음 덩어리 수
    words = re.findall(r"[A-Za-z']+", text)
    n = 0
    for w in words:
        w = w.lower()
        k = len(re.findall(r"[aeiouy]+", w))
        if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and k > 1:
            k -= 1  # 묵음 e (time, make)
        n += max(1, k)
    return n


def trim_silence(y: np.ndarray, sr: int, top_db: float = 35.0) -> np.ndarray:
    import librosa
    if len(y) == 0:
        return y
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt


def extract(y: np.ndarray, sr: int = config.SAMPLE_RATE, text: str | None = None,
            lang: str = "ko") -> Prosody:
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if sr != config.SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=config.SAMPLE_RATE)
        sr = config.SAMPLE_RATE
    y = trim_silence(y, sr)
    dur = len(y) / sr
    if dur < 0.2:
        return Prosody(dur, 0, 0, 0, 0, -80, 0, 0, None)

    # 음량
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-5))
    loud = db > (db.max() - 30)  # 말소리 프레임

    # 피치: YIN + 음량 기반 유성음 판정 (pYIN보다 10배 이상 빠름 → 실시간용)
    f0 = librosa.yin(y, fmin=F0_MIN, fmax=F0_MAX, sr=sr, frame_length=FRAME, hop_length=HOP)
    n = min(len(f0), len(loud))
    f0, loud_f = f0[:n], loud[:n]
    # 유성음: 충분히 크고, 피치가 경계값에 붙지 않은 프레임
    voiced = loud_f & (f0 > F0_MIN * 1.05) & (f0 < F0_MAX * 0.95)
    # 옥타브 튐 제거: 중앙값에서 ±1옥타브 이내만 사용
    if voiced.sum() > 5:
        med = np.median(f0[voiced])
        voiced &= (f0 > med / 1.9) & (f0 < med * 1.9)
    fv = f0[voiced]
    if len(fv) > 5:
        st = hz_to_st(fv)
        f0_mean_st, f0_std_st = float(st.mean()), float(st.std())
        f0_range = float(np.percentile(st, 95) - np.percentile(st, 5))
        f0_mean_hz = float(np.exp(np.log(fv).mean()))
    else:
        f0_mean_st = f0_std_st = f0_range = f0_mean_hz = 0.0

    rate = None
    syl = count_syllables(text or "", lang)
    if syl:
        rate = syl / dur

    return Prosody(
        duration_s=dur,
        f0_mean_st=f0_mean_st,
        f0_std_st=f0_std_st,
        f0_range_st=f0_range,
        f0_mean_hz=f0_mean_hz,
        energy_db=float(db[loud].mean()),
        energy_std_db=float(db[loud].std()),
        voiced_ratio=float(voiced.mean()),
        speech_rate=rate,
    )


def pause_stats(y: np.ndarray, sr: int = config.SAMPLE_RATE, min_gap: float = 0.15,
                top_db: float = 30.0) -> tuple[int, float]:
    """문장 중간 쉼: (min_gap초 이상 소리가 끊긴 횟수, 쉰 시간 ÷ 발화 길이). 앞뒤 무음은 제외."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    if sr != config.SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=config.SAMPLE_RATE)
        sr = config.SAMPLE_RATE
    y = trim_silence(y, sr)
    if len(y) < sr * 0.2:
        return 0, 0.0
    iv = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=HOP)
    gaps = [(iv[i + 1][0] - iv[i][1]) / sr for i in range(len(iv) - 1)]
    gaps = [g for g in gaps if g >= min_gap]
    return len(gaps), float(sum(gaps) / (len(y) / sr))


def delta(p: Prosody, base: dict) -> dict:
    """화자 기준선(평온한 등록 음성) 대비 변화량.

    같은 '높은 목소리'라도 원래 목소리가 높은 사람과 낮은 사람은 다르므로,
    감정은 절대값이 아니라 '자기 평소 대비' 변화로 판단한다.
    """
    d = {
        "pitch_st": p.f0_mean_st - base["f0_mean_st"] if p.f0_mean_st else 0.0,
        "pitch_var": (p.f0_std_st / base["f0_std_st"]) if base.get("f0_std_st") else 1.0,
        "energy_db": p.energy_db - base["energy_db"],
        "rate": (p.speech_rate / base["speech_rate"]) if (p.speech_rate and base.get("speech_rate")) else 1.0,
    }
    return {k: round(float(v), 3) for k, v in d.items()}
