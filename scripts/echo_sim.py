"""에코(스피커 소리 섞임) 판단 시험 — GPU·휴대폰 없이, 동시통역 연결을 소리로 흉내 낸다.

  .venv/bin/python scripts/echo_sim.py

흉내
  사용자 한국어 = eval_real/T1_*.wav, 서버가 보내는 영어 = out/s2st/gemini_live/T1_*.wav
  영어는 한국어가 끝나기 약 0.5초 전에 나오기 시작 (실측 중앙값 −489 ms), 0.24초 조각으로 실시간 전송
  휴대폰: 받은 뒤 0.16초에 재생 · 마이크 소리는 0.08초 뒤 서버 도착
  마이크 = 내 말 + 잡음(−65 dBFS) + 스피커 소리(재생 영어를 휴대폰 스피커처럼 거르고 방 울림을 더해서)
  조건: 이어폰(섞임 없음) / 섞임 크기 = 내 말보다 −30 · −20 · −10 · 0 dB

재는 것
  모은 양 (말한 양 대비), 모은 소리 속 스피커 소리 크기 (내 말 대비 dB, 높을수록 나쁨), 판단 결과
  예전 방식(영어가 나오면 늘 버림)과 비교
"""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import voice_learn as VL  # noqa: E402

SR, OSR = 16000, 22050
SEND_TO_PLAY, UPLINK = 0.16, 0.08


def load(p, sr):
    y, s = sf.read(p, dtype="float32")
    return librosa.resample(y.mean(1) if y.ndim > 1 else y, orig_sr=s, target_sr=sr)


KO = [load(p, SR) for p in sorted((ROOT / "eval_real").glob("T1_*.wav"))]
EN = [load(p, OSR) for p in sorted((ROOT / "out" / "s2st" / "gemini_live").glob("T1_*.wav"))]
rng0 = np.random.default_rng(0)
IR = rng0.standard_normal(int(0.3 * SR)) * np.exp(-np.arange(int(0.3 * SR)) / (0.3 * SR / 6.9))
IR[0] = 8.0
IR /= np.sqrt((IR ** 2).sum())
SPK = butter(4, [300, 4000], btype="band", fs=SR, output="sos")


def rms_db(y):
    return 10 * np.log10(np.mean(y ** 2) + 1e-12)


def connection(idx, leak_db, rng):
    """문장 idx 들로 한 연결. → (mic 16k, 내 말만, 스피커 소리만, 서버 영어 조각 [(보낸 시각, 조각)])"""
    T = 1.0
    plan = []
    for i in idx:
        ko, en = KO[i % len(KO)], EN[i % len(EN)]
        s = T
        p = s + max(0.8, len(ko) / SR - 0.5 + rng.uniform(-0.3, 0.3))
        plan.append((s, ko, p, en))
        T = max(s + len(ko) / SR, p + len(en) / OSR * rng.uniform(0.5, 1.0)) + rng.uniform(0.3, 1.0)
    total = max(max(p + len(en) / OSR, s + len(ko) / SR) for s, ko, p, en in plan) + 2.5
    n = int(total * SR)
    user, play = np.zeros(n, np.float32), np.zeros(n, np.float32)
    blocks = []
    for s, ko, p, en in plan:
        a = int(s * SR)
        user[a:a + len(ko)] += ko[: n - a]
        e16 = librosa.resample(en, orig_sr=OSR, target_sr=SR)
        b = int(p * SR)
        play[b:b + len(e16)] += e16[: n - b]
        blk = int(0.24 * OSR)
        for j in range(0, len(en), blk):
            blocks.append((p - SEND_TO_PLAY + j / OSR + rng.uniform(-0.03, 0.03), en[j:j + blk] * 0.7))
    leak = np.zeros(n, np.float32)
    if leak_db is not None:
        lk = fftconvolve(sosfilt(SPK, play), IR)[:n]
        d = int(0.02 * SR)
        lk = np.concatenate([np.zeros(d), lk[:-d]])
        g = 10 ** ((rms_db(user[user != 0]) + leak_db - rms_db(lk[lk != 0])) / 20)
        leak = (lk * g).astype(np.float32)
    noise = (rng.standard_normal(n) * 10 ** (-65 / 20)).astype(np.float32)
    return user + leak + noise, user, leak, sorted(blocks, key=lambda x: x[0])


def run(mic, blocks, name=None, force_yes=False):
    col = VL.Collector(name)
    if force_yes:
        col._decide = lambda: setattr(col, "echo", "yes")
        col._decide()
    ev = [(t, "out", y) for t, y in blocks]
    hop = int(0.1 * SR)
    ev += [((i + hop) / SR + UPLINK, "mic", mic[i:i + hop]) for i in range(0, len(mic), hop)]
    got = []
    for t, kind, y in sorted(ev, key=lambda x: x[0]):
        if kind == "out":
            col.add_output(y, OSR, t)
        else:
            got += col.feed((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes(), t)
    got += col.finish()
    return col, got


def contamination(col, user, leak):
    """모은 덩어리마다 스피커 소리 크기 (내 말 대비 dB) — 서버 도착 시각 → 녹음 시각."""
    out = []
    for a, b in col.emitted:
        i, j = int((a - UPLINK) * SR), int((b - UPLINK) * SR)
        u, lk = user[max(0, i):j], leak[max(0, i):j]
        out.append(rms_db(lk) - rms_db(u) if np.any(lk) else -99.0)
    return out


def main():
    rng = np.random.default_rng(1)
    sets = [list(rng.permutation(len(KO))[:5]) for _ in range(4)]      # 한 연결에 5문장, 연결 4개 (조건마다 같은 문장)
    print("조건           | 방식 | 판단(연결 4개) | 모은 양 (말한 양 대비) | 스피커 소리 최악 (내 말 대비) | 섞인 덩어리 (−25 dB 넘음)")
    for leak_db in (None, -30, -20, -10, 0):
        for mode in ("예전", "새"):
            tot_user = tot_got = 0.0
            worst, bad, decided = -99.0, 0, []
            for rep, idx in enumerate(sets):
                mic, user, leak, blocks = connection(idx, leak_db, np.random.default_rng(100 + rep))
                col, got = run(mic, blocks, force_yes=(mode == "예전"))
                tot_user += sum(len(KO[i]) for i in idx) / SR
                tot_got += sum(len(g) for g in got) / SR
                c = contamination(col, user, leak)
                worst = max([worst] + c)
                bad += sum(x > -25 for x in c)
                decided.append(col.echo or "모름")
            cond = "이어폰" if leak_db is None else f"섞임 {leak_db:+d} dB"
            print(f"{cond:13s} | {mode:4s} | {','.join(decided):14s} | "
                  f"{tot_got:5.1f}/{tot_user:5.1f}초 = {tot_got / tot_user * 100:3.0f}% | {worst:6.1f} dB | {bad}개", flush=True)


if __name__ == "__main__" and "--seq" not in sys.argv:
    main()


def sequence():
    """짧은 연결(1문장)을 이어서: 이어폰 6번 → 이어폰 빼고 4번. 지난 판단(echo.json)을 이어 쓰는지, 뺐을 때 섞인 걸 거르는지."""
    import tempfile
    tmp = Path(tempfile.mkdtemp()) / "echo.json"
    VL._echo_path = lambda name: tmp                    # 시험용 기록 위치
    tmp.parent.mkdir(exist_ok=True)
    print("\n짧은 연결 이어 쓰기 (연결마다 1문장)")
    for k, leak_db in enumerate([None] * 6 + [-20] * 4):
        mic, user, leak, blocks = connection([k % len(KO)], leak_db, np.random.default_rng(200 + k))
        col, got = run(mic, blocks, name="x")
        c = contamination(col, user, leak)
        print(f"  {k + 1:2d}번째 {'이어폰' if leak_db is None else '스피커 −20 dB':9s} 판단 {str(col.echo):4s} "
              f"모음 {sum(len(g) for g in got) / SR:4.1f}/{len(KO[k % len(KO)]) / SR:4.1f}초 "
              f"섞인 덩어리 {sum(x > -25 for x in c)}개 · {col.echo_info()}")


if __name__ == "__main__" and "--seq" in sys.argv:
    sequence()
