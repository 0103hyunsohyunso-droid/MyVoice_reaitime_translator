"""모은 목소리의 '같은 사람 확인' 기준선 맞추기 — 목소리 은행(Zeroth 115명, 같은 녹음 환경)으로.

  python scripts/spk_calib.py        # (Pod, GPU)

흉내: 사람마다 문장 4개 = 등록 녹음(평균 지문), 나머지 문장에서 1.5초 · 2.5초 · 4초를 잘라 = 동시통역 중 모은 말 덩어리
  같은 사람 점수: 그 사람 등록 지문과의 코사인 / 다른 사람 점수: 다른 114명 등록 지문과의 코사인
  기준선마다: 같은 사람을 버리는 비율(오판) · 다른 사람을 받는 비율(옆 사람 섞임)
결과: logs/spk_calib.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.speaker_verify import emb_ecapa  # noqa: E402

BANK = ROOT / "data" / "bank" / "zeroth"
DURS = (1.5, 2.5, 4.0)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def embed_all(rng):
    """은행 사람마다 등록 지문 + 잘라 낸 조각 지문. 이현서(다른 녹음 환경) 조각도 (앱 등록 녹음 vs 코퍼스 한국어)."""
    enroll, probes = {}, {d: [] for d in DURS}
    spks = sorted(p for p in BANK.iterdir() if p.is_dir())
    for i, sp in enumerate(spks):
        clips = sorted(sp.glob("*.wav"))
        if len(clips) < 12:
            continue
        rng.shuffle(clips)
        enroll[sp.name] = unit(np.mean([emb_ecapa(sf.read(c, dtype="float32")[0]) for c in clips[:4]], 0))
        for c in clips[4:12]:
            y, sr = sf.read(c, dtype="float32")
            for d in DURS:
                n = int(d * sr)
                if len(y) >= n:
                    a = rng.integers(0, len(y) - n + 1)
                    probes[d].append((sp.name, unit(emb_ecapa(y[a:a + n]))))
        if i % 40 == 0:
            print(f"[calib] {i + 1}/{len(spks)}명", flush=True)
    # 다른 녹음 환경: 등록 = 앱 녹음(profiles/이현서/clips), 조각 = 코퍼스 한국어 (아까 시험에서 20% 오판 난 상황)
    import librosa
    cross = {d: [] for d in DURS}
    app = sorted((ROOT / "profiles" / "이현서" / "clips").glob("*.wav"))
    ko = sorted((ROOT / "data" / "corpus" / "hyunseo" / "wavs").glob("A*.wav"))[:40]
    xe = None
    if app and ko:
        xe = unit(np.mean([emb_ecapa(librosa.load(c, sr=16000)[0]) for c in app], 0))
        for c in ko:
            y, _ = librosa.load(c, sr=16000)
            for d in DURS:
                n = int(d * 16000)
                if len(y) >= n:
                    a = rng.integers(0, len(y) - n + 1)
                    cross[d].append(unit(emb_ecapa(y[a:a + n])))
    return enroll, probes, xe, cross


def snorm(cos_t: np.ndarray, cos_cohort: np.ndarray, k: int = 20) -> np.ndarray:
    """점수 정규화: (목표 코사인 − 비슷한 사람 상위 k명 평균) / 그 표준편차. 녹음 환경 탓에 전부 낮아져도 순위는 유지."""
    top = np.sort(cos_cohort, axis=-1)[..., -k:]
    return (cos_t - top.mean(-1)) / (top.std(-1) + 1e-6)


def main():
    rng = np.random.default_rng(0)
    enroll, probes, xe, cross = embed_all(rng)
    names = list(enroll)
    E = np.stack([enroll[n] for n in names])
    res = {"speakers": len(names), "by_dur": {}}
    for d in DURS:
        same, diff, zs, zd = [], [], [], []
        for n, e in probes[d]:
            cos = E @ e
            k = names.index(n)
            others = [j for j in range(len(names)) if j != k]
            same.append(float(cos[k]))
            zs.append(float(snorm(cos[k], cos[[j for j in others]])))
            for j in others[::3]:                       # 다른 사람(목표 j): 비교 집단 = 본인 k·목표 j 뺀 나머지
                diff.append(float(cos[j]))
                zd.append(float(snorm(cos[j], cos[[m for m in others if m != j]])))
        same, diff, zs, zd = map(np.array, (same, diff, zs, zd))
        xc = np.array([float(xe @ e) for e in cross[d]]) if xe is not None else np.zeros(0)
        xz = np.array([float(snorm(xe @ e, E @ e)) for e in cross[d]]) if xe is not None else np.zeros(0)
        r = {"n_same": len(same), "n_diff": len(diff), "raw": {}, "snorm": {}}
        print(f"[calib] {d}초 조각 (같은 사람 {len(same)} · 다른 사람 {len(diff)} · 다른 녹음 환경 이현서 {len(xc)})", flush=True)
        for th in (0.4, 0.45, 0.5, 0.55):
            r["raw"][th] = [round(float((same < th).mean() * 100), 1), round(float((diff >= th).mean() * 100), 2),
                            round(float((xc < th).mean() * 100), 1) if len(xc) else None]
            print(f"   코사인 기준 {th}: 같은 사람 버림 {r['raw'][th][0]}% · 다른 사람 받음 {r['raw'][th][1]}% · "
                  f"다른 환경 이현서 버림 {r['raw'][th][2]}%", flush=True)
        for th in (1.0, 1.5, 2.0, 2.5, 3.0):
            r["snorm"][th] = [round(float((zs < th).mean() * 100), 1), round(float((zd >= th).mean() * 100), 2),
                              round(float((xz < th).mean() * 100), 1) if len(xz) else None]
            print(f"   정규화 기준 {th}: 같은 사람 버림 {r['snorm'][th][0]}% · 다른 사람 받음 {r['snorm'][th][1]}% · "
                  f"다른 환경 이현서 버림 {r['snorm'][th][2]}%", flush=True)
        res["by_dur"][d] = r
    (ROOT / "logs" / "spk_calib.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
