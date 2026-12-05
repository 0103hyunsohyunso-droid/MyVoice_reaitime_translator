"""모은 목소리 '같은 사람 확인' 정책 비교 — 쓰는 동안 들어오는 말 덩어리를 차례로 흉내 (Pod, GPU).

  python scripts/spk_stream_sim.py

상황 두 가지
  다른 녹음 환경: 등록 = 이현서 앱 녹음, 모이는 말 = 이현서 코퍼스 한국어 (아까 실제 시험에서 20% 오판)
  같은 녹음 환경: 은행(Zeroth) 20명 각자 — 등록 = 문장 4개, 모이는 말 = 나머지 문장
  옆 사람 목소리: 모이는 말 사이에 은행의 다른 사람 덩어리를 20% 섞음 (같은 환경이 가장 어려운 경우)
  덩어리 길이는 실제처럼 1.2~4초

정책
  A 지금: 등록 지문과 코사인 0.45
  B 길이별 기준: 1.5초 미만 0.45 · 3.5초 미만 0.5 · 그 이상 0.55 (은행에서 '다른 사람 받음' 약 3% 이하가 되게)
  C 평소 마이크 지문 추가: 받아들인 덩어리 평균 지문(5개 이상부터)과 등록 지문 중 가까운 쪽, 기준 0.45
  D = B + C
"""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.speaker_verify import emb_ecapa  # noqa: E402

BANK = ROOT / "data" / "bank" / "zeroth"


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def crop(y, rng, sr=16000):
    d = rng.uniform(1.2, 4.0)
    n = min(len(y), int(d * sr))
    a = rng.integers(0, len(y) - n + 1)
    return y[a:a + n]


def thr_len(sec: float) -> float:
    return 0.45 if sec < 1.5 else (0.5 if sec < 3.5 else 0.55)


def run_policy(enroll, stream, pol):
    """stream = [(지문, 길이초, 본인인지)] → (본인 버림 %, 옆 사람 받음 %)"""
    acc = []
    rej_same = n_same = acc_other = n_other = 0
    for e, sec, mine in stream:
        cos = float(enroll @ e)
        if pol in ("C", "D") and len(acc) >= 5:
            cos = max(cos, float(unit(np.mean(acc, 0)) @ e))
        th = thr_len(sec) if pol in ("B", "D") else 0.45
        ok = cos >= th
        if ok:
            acc.append(e)
        if mine:
            n_same += 1
            rej_same += not ok
        else:
            n_other += 1
            acc_other += ok
    return rej_same / max(n_same, 1) * 100, acc_other / max(n_other, 1) * 100


def main():
    rng = np.random.default_rng(0)
    spks = sorted(p for p in BANK.iterdir() if p.is_dir() and len(list(p.glob("*.wav"))) >= 30)
    load = lambda p: librosa.load(p, sr=16000)[0]   # noqa: E731

    def other_clip(exclude):
        sp = spks[rng.integers(len(spks))]
        while sp.name == exclude:
            sp = spks[rng.integers(len(spks))]
        cs = sorted(sp.glob("*.wav"))
        y = crop(load(cs[rng.integers(len(cs))]), rng)
        return unit(emb_ecapa(y)), len(y) / 16000

    def build_stream(mine_clips, exclude):
        st = []
        for c in mine_clips:
            y = crop(load(c), rng)
            st.append((unit(emb_ecapa(y)), len(y) / 16000, True))
            if rng.random() < 0.25:
                e, sec = other_clip(exclude)
                st.append((e, sec, False))
        return st

    results = {}
    # 다른 녹음 환경 (이현서)
    app = sorted((ROOT / "profiles" / "이현서" / "clips").glob("*.wav"))
    ko = sorted((ROOT / "data" / "corpus" / "hyunseo" / "wavs").glob("A*.wav"))
    rng.shuffle(ko)
    enroll = unit(np.mean([emb_ecapa(load(c)) for c in app], 0))
    stream = build_stream(ko[:80], None)
    results["다른 녹음 환경 (이현서)"] = {p: run_policy(enroll, stream, p) for p in "ABCD"}
    # 같은 녹음 환경 (은행 20명)
    same = {p: [] for p in "ABCD"}
    for sp in spks[:20]:
        cs = sorted(sp.glob("*.wav"))
        rng.shuffle(cs)
        enroll = unit(np.mean([emb_ecapa(load(c)) for c in cs[:4]], 0))
        stream = build_stream(cs[4:30], sp.name)
        for p in "ABCD":
            same[p].append(run_policy(enroll, stream, p))
    results["같은 녹음 환경 (은행 20명 평균)"] = {p: tuple(np.mean(same[p], 0)) for p in "ABCD"}
    names = {"A": "A 지금 (0.45)", "B": "B 길이별 기준", "C": "C 평소 마이크 지문 추가", "D": "D 길이별 + 평소 지문"}
    for k, v in results.items():
        print(f"[spk] {k}")
        for p, (rs, ao) in v.items():
            print(f"[spk]   {names[p]:22s} 본인 버림 {rs:5.1f}% · 옆 사람 받음 {ao:5.1f}%")


if __name__ == "__main__":
    main()
