"""진짜 목소리 vs 변환 소리: '목소리 질'이 어디서 다른지 재기 (12-06, Pod CPU 또는 librosa 있는 곳, 1분 안).

  python scripts/voice_gap.py --profile 라니 --conv /root/listen_me/라니
      → logs/voice_gap_라니.json  (--conv 폴더의 *.wav 마다 한 줄. real.wav 는 빼고 등록 녹음 전체를 '진짜'로 씀)

왜: 엄마(라니) 변환 소리가 나이를 못 살린다는 사용자 귀 (12-06). 목소리를 더 모아 나아지면 같은 잣대로 다시 재서
    '무엇이 부족했는지'(차이가 줄어든 항목)를 찾으려고, 지금 차이부터 재 둔다.
잣대 (scripts/voice_traits.py 12-06 를 그대로 + 고음 비율). 나이 들면 보통: 높이↓(여성) · 떨림↑ · 세기 흔들림↑ · 또렷함↓
  pitch_hz     목소리 높이 중앙값 (Hz)
  pitch_range  높낮이 폭: 유성 구간 반음의 10~90% 폭 — 말투(억양)라 대부분 원문(Gemini) 몫
  wobble       떨림: 억양(90 ms 평균)을 뺀 음높이 잔떨림 (센트, 100 센트 = 반음)
  shimmer_db   세기 흔들림: 같은 방식으로 세기 (dB)
  cpp          또렷함 (CPP, dB): 낮을수록 숨 섞이고 거친 소리
  tilt         고음 비율: 1~5 kHz 에너지 − 0~1 kHz 에너지 (dB). 높을수록 밝고 쨍함
  rate         말 빠르기 (음절 봉우리/초) — 변환이 아니라 원문(Gemini) 몫
비교 주의: 진짜 = 한국어 등록 녹음, 변환 = 영어 3문장. 높이·떨림·또렷함·고음은 언어 영향이 작고, 폭·빠르기는 큼.
목소리 녹음은 생체 정보: 숫자만 저장.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SR, HOP = 16000, 160
KEYS = ("pitch_hz", "pitch_range", "wobble", "shimmer_db", "cpp", "tilt", "rate")


def traits(y):
    y = librosa.effects.trim(y, top_db=35)[0]
    f0p, vf, _ = librosa.pyin(y, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=HOP)
    f0y = librosa.yin(y, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=HOP)
    n = min(len(f0p), len(f0y))
    f0p, vf, f0y = f0p[:n], vf[:n], f0y[:n]
    v = vf & np.isfinite(f0p) & (np.abs(12 * np.log2(f0y / np.where(np.isfinite(f0p), f0p, 1.0))) < 1)
    stf = np.where(v, 12 * np.log2(f0y / 55.0), np.nan)
    st = stf[v]
    segs = [seg for seg in np.split(np.arange(n), np.where(np.diff(v.astype(int)) != 0)[0] + 1)
            if v[seg[0]] and len(seg) >= 15]
    wob = [np.abs(stf[seg][4:-4] - np.convolve(stf[seg], np.ones(9) / 9, mode="valid")) for seg in segs]
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=HOP)[0][:n]
    db = 20 * np.log10(rms + 1e-9)
    shim = [np.abs(db[seg][4:-4] - np.convolve(db[seg], np.ones(9) / 9, mode="valid")) for seg in segs]
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP, win_length=640))[:, :n] + 1e-9
    cep = np.fft.irfft(20 * np.log10(S), axis=0)[:512]
    q = np.arange(512) / SR
    lo, hi = int(SR / 500), int(SR / 60)
    A = np.vstack([q[lo:hi], np.ones(hi - lo)]).T
    cpps = []
    for t in np.where(v[:S.shape[1]])[0]:
        c = cep[:, t]
        k = lo + int(np.argmax(c[lo:hi]))
        m, b = np.linalg.lstsq(A, c[lo:hi], rcond=None)[0]
        cpps.append(c[k] - (m * q[k] + b))
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    P = (S[:, v[:S.shape[1]]] ** 2).sum(1)
    tilt = 10 * np.log10(P[(f >= 1000) & (f < 5000)].sum() / P[f < 1000].sum())
    dbs = np.convolve(db, np.ones(5) / 5, mode="same")
    pk, _ = find_peaks(dbs, prominence=2, distance=8)
    pk = [p for p in pk if vf[p] and dbs[p] > dbs.max() - 25]
    speech = dbs > dbs.max() - 30
    t_speech, run = 0, 0
    for sp in speech:
        if sp:
            t_speech += 1 + (run if run <= 30 else 0)
            run = 0
        else:
            run += 1
    cat = lambda xs: np.concatenate(xs) if xs else np.array([np.nan])
    return {"pitch_hz": float(np.median(f0y[v])), "pitch_range": float(np.percentile(st, 90) - np.percentile(st, 10)),
            "wobble": float(np.mean(cat(wob)) * 100), "shimmer_db": float(np.mean(cat(shim))),
            "cpp": float(np.median(cpps)), "tilt": float(tilt), "rate": len(pk) / (t_speech * HOP / SR + 1e-9),
            "dur": len(y) / SR}


def avg(rows):
    w = np.array([r["dur"] for r in rows])
    return {k: round(float(np.average([r[k] for r in rows], weights=w)), 2) for k in KEYS} | {"sec": round(float(w.sum()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--conv", required=True, help="변환 소리 폴더 (cur.wav, m9000.wav …)")
    a = ap.parse_args()
    from pipeline import profile as prof
    from pipeline import voice_learn as VL
    clips = sorted((prof.profile_dir(a.profile) / "clips").glob("*.wav"))
    clips = [c for c in clips if not VL.enroll_problem(*librosa.load(c, sr=None))]   # 앱 참조·목표와 같은 녹음만 (품질 검사 통과)
    out = {"진짜 (평온 녹음)": avg([traits(librosa.load(c, sr=SR)[0]) for c in clips if c.name.startswith("neutral")]),
           "진짜 (등록 녹음 전부)": avg([traits(librosa.load(c, sr=SR)[0]) for c in clips])}
    for w in sorted(Path(a.conv).glob("*.wav")):
        if w.stem != "real":
            out[w.stem] = avg([traits(librosa.load(w, sr=SR)[0])])
    src = sorted((ROOT / "out" / "s2st" / "gemini_live").glob("T1_*.wav"))[:3]
    out["변환 전 Gemini 영어"] = avg([traits(librosa.load(s, sr=SR)[0]) for s in src])
    (ROOT / "logs" / f"voice_gap_{a.profile}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'':22s}" + "".join(f"{k:>12s}" for k in KEYS + ("sec",)))
    for name, r in out.items():
        print(f"{name:22s}" + "".join(f"{r[k]:12.2f}" for k in KEYS + ("sec",)), flush=True)


if __name__ == "__main__":
    main()
