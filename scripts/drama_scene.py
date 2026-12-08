"""시험용 '드라마 장면' 만들기 (12-08, 영상 더빙 개발용): 공개 한국어 음성(Zeroth, CC BY 4.0)으로
2~3명이 번갈아 말하는 장면 + 만든 배경음악 + 방 울림 → 영상(mp4). 누가 언제 말했는지 '정답'을 같이 저장해서
화자 나누기 · 목소리 닮은 정도를 채점할 수 있다. 실제 배우·드라마 소리는 쓰지 않는다 (허락 문제).

  python scripts/drama_scene.py --out out/dub_scenes            (Pod: data/bank/zeroth 필요)
나오는 것 (장면마다 <out>/<이름>/):
  scene.mp4 · scene.wav (44.1 kHz 스테레오) · dialogue.wav (울림 넣기 전 대사만) · bgm.wav (배경음만)
  truth.json: {"speakers": {"A": "zeroth_xxx", ...}, "turns": [{"start","end","spk","clip"}],
               "held": {"A": [장면에 안 쓴 그 사람 녹음 경로 …]}}   ← held = 닮은 정도 채점 기준 (장면에 안 나온 목소리)
배경음악은 코드로 만든 소리(화음 · 뜯는 소리 · 북)라 저작권 문제가 없다."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data" / "bank" / "zeroth"
SR = 44100


def write(path: Path, y: np.ndarray, sr: int) -> None:
    """Pod 저장 공간(네트워크)에 큰 wav 를 바로 쓰면 가끔 libsndfile 오류 → 로컬에 쓰고 옮김."""
    import shutil
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp = f.name
    sf.write(tmp, y, sr)
    shutil.move(tmp, path)


def f0_median(spk: Path, n: int = 3) -> float:
    vals = []
    for c in sorted(spk.glob("*.wav"))[:n]:
        y, _ = librosa.load(c, sr=16000)
        f = librosa.yin(y, fmin=60, fmax=400, sr=16000)
        e = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0][: len(f)]
        f = f[: len(e)][e > np.percentile(e, 60)]
        if len(f):
            vals.append(float(np.median(f)))
    return float(np.median(vals)) if vals else 0.0


def pick_speakers(rng) -> dict:
    """목소리 높이로 여자 둘(높은 쪽) · 남자 둘(낮은 쪽)을 고름. 녹음이 넉넉한(4분 이상) 사람만."""
    meta = json.loads((BANK / "meta.json").read_text())
    ok = [s for s, m in meta.items() if m["seconds"] >= 240]
    f0 = {s: f0_median(BANK / s) for s in ok}
    hi = sorted(ok, key=lambda s: -f0[s])
    lo = sorted(ok, key=lambda s: f0[s])
    fem = [s for s in hi if f0[s] > 165][:6]
    mal = [s for s in lo if 0 < f0[s] < 150][:6]
    rng.shuffle(fem)
    rng.shuffle(mal)
    print("[scene] 높이(Hz):", {s: round(f0[s]) for s in fem + mal}, flush=True)
    return {**{f"F{i + 1}": s for i, s in enumerate(fem)}, **{f"M{i + 1}": s for i, s in enumerate(mal)}}


def room(y: np.ndarray, rng, rt60: float, wet_db: float) -> np.ndarray:
    """간단한 방 울림: 점점 작아지는 잡음 모양의 울림을 살짝 섞음."""
    n = int(rt60 * SR)
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir = ir / np.sqrt(np.sum(ir ** 2))
    from scipy.signal import fftconvolve
    wet = fftconvolve(y, ir)[: len(y)]
    return y + wet * 10 ** (wet_db / 20) * (np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(wet ** 2)) + 1e-9))


def music(dur: float, rng, bpm: float = 84) -> np.ndarray:
    """코드로 만든 잔잔한 배경음악 (스테레오): 화음 깔개 + 뜯는 소리 아르페지오 + 작은 북."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2), np.float32)
    beat = 60 / bpm
    bar = 4 * beat
    prog = [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]]      # C G Am F
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    for b in range(int(dur / bar) + 1):
        ch = prog[b % 4]
        s0, s1 = int(b * bar * SR), min(n, int((b + 1) * bar * SR))
        if s0 >= n:
            break
        tt = t[s0:s1] - b * bar
        env = np.minimum(1, tt / 0.6) * np.minimum(1, (bar - tt) / 0.4)
        for i, m in enumerate(ch):
            for det, pan in ((-0.15, 0), (0.15, 1)):
                f = hz(m - 12) * 2 ** (det / 1200)
                out[s0:s1, pan] += 0.05 * env * (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt))
        for k in range(8):                                                # 8분음표 아르페지오 (Karplus-Strong)
            st = int((b * bar + k * beat / 2) * SR)
            if st >= n:
                break
            f = hz(ch[k % 3] + 12)
            L = max(2, int(SR / f))
            buf = rng.uniform(-1, 1, L)
            m_ = min(int(1.2 * SR), n - st)
            y = np.zeros(m_)
            for j in range(m_):
                y[j] = buf[j % L]
                buf[j % L] = 0.996 * 0.5 * (buf[j % L] + buf[(j + 1) % L])
            pan = 0.3 + 0.4 * (k % 2)
            out[st:st + m_, 0] += 0.06 * y * (1 - pan)
            out[st:st + m_, 1] += 0.06 * y * pan
        for k in range(4):                                                # 북 (낮은 소리 + 짧은 잡음)
            st = int((b * bar + k * beat) * SR)
            if st >= n:
                break
            m_ = min(int(0.25 * SR), n - st)
            tk = np.arange(m_) / SR
            kick = np.sin(2 * np.pi * (50 + 60 * np.exp(-tk * 30)) * tk) * np.exp(-tk * 12) * (0.25 if k % 2 == 0 else 0.0)
            hat = rng.standard_normal(m_) * np.exp(-tk * 60) * 0.02
            out[st:st + m_] += (kick + hat)[:, None]
    amb = np.cumsum(rng.standard_normal((n, 2)), 0)                    # 방 소음 (낮은 웅웅거림)
    amb = amb - np.mean(amb, 0)
    amb = amb / (np.abs(amb).max() + 1e-9) * 0.004
    return (out + amb).astype(np.float32)


def phrases(clips: list[Path], rng) -> list[tuple[Path, np.ndarray]]:
    """녹음을 쉼에서 잘라 1~3.5초 말토막으로 (드라마처럼 짧게 주고받는 장면용)."""
    out = []
    for c in clips:
        y, _ = librosa.load(c, sr=SR)
        iv = librosa.effects.split(y, top_db=32, frame_length=2048, hop_length=512)
        cur = None
        for a, b in iv:
            if cur is not None and (a - cur[1]) / SR < 0.35 and (b - cur[0]) / SR <= 3.5:
                cur = (cur[0], b)
                continue
            if cur is not None and (cur[1] - cur[0]) / SR >= 1.0:
                out.append((c, y[cur[0]:cur[1]]))
            cur = (a, b)
        if cur is not None and (cur[1] - cur[0]) / SR >= 1.0:
            out.append((c, y[cur[0]:cur[1]]))
    return out


def build(name: str, cast: dict, order: str, dur: float, out: Path, rng, used: set, short: bool = False,
          bgm_db: float = -14.0, once: bool = False, bits: str = "") -> None:
    """order: 말하는 차례 글자 (예 'ABAB…'). cast: 글자 → zeroth 화자. 장면 길이가 dur 초가 될 때까지 차례대로 말함.
    short: 녹음 한 개 대신 1~3.5초 말토막 1~2개씩, 쉼은 0.05~0.4초, 겹침 더 자주 (빠르게 주고받는 드라마 장면).
    bgm_db: 배경음악 크기 (대사 대비) · once: order 를 한 번만 (되풀이 안 함) · bits: 단역 글자 (차례마다 말토막 1개만)."""
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    clips = {k: [c for c in sorted((BANK / s).glob("*.wav"))] for k, s in cast.items()}
    if short:                                    # 앞쪽 녹음 12개만 말토막으로 (나머지는 채점 기준으로 남김)
        ph = {k: phrases(clips[k][:12], rng) for k in cast}
    pos = {k: 0 for k in cast}
    gain = {k: 10 ** (rng.uniform(-3, 3) / 20) for k in cast}           # 사람마다 크기 조금씩 다르게
    rt = {k: (rng.uniform(0.25, 0.45), rng.uniform(-16, -10)) for k in cast}
    turns, t, i = [], 0.6, 0
    dia = np.zeros(int((dur + 15) * SR), np.float32)
    per = {k: np.zeros_like(dia) for k in cast}
    while t < dur and not (once and i >= len(order)):
        k = order[i % len(order)] if order != "random" else (
            rng.choice([x for x in cast if not turns or x != turns[-1]["spk"]]))
        i += 1
        if short:
            n_ph = 1 if rng.random() < 0.6 or k in bits else 2
            got = ph[k][pos[k]:pos[k] + n_ph]
            pos[k] += n_ph
            if not got:
                break
            c = got[0][0]
            y = np.concatenate([np.concatenate([g[1], np.zeros(int(0.25 * SR), np.float32)]) for g in got])[: -int(0.25 * SR)]
            y = y * gain[k]
        else:
            c = clips[k][pos[k]]
            pos[k] += 1
            y, _ = librosa.load(c, sr=SR)
            y = librosa.effects.trim(y, top_db=35)[0] * gain[k]
        if turns and rng.random() < (0.25 if short else 0.15):           # 가끔 앞사람 말 끝에 살짝 겹침
            t = max(turns[-1]["end"] - 0.3, turns[-1]["start"] + 0.5)
        s = int(t * SR)
        per[k][s:s + len(y)] += y
        turns.append({"start": round(t, 3), "end": round(t + len(y) / SR, 3), "spk": k, "clip": str(c.relative_to(ROOT))})
        t += len(y) / SR + (rng.uniform(0.05, 0.4) if short else rng.uniform(0.15, 0.7))
    end = turns[-1]["end"] + 1.0
    n = int(end * SR)
    dry = sum(p[:n] for p in per.values())
    wetd = sum(room(per[k][:n], rng, *rt[k]) for k in cast)
    bgm = music(end, rng)
    sp = np.sqrt(np.mean(dry[np.abs(dry) > 1e-4] ** 2))
    bgm *= sp * 10 ** (bgm_db / 20) / (np.sqrt(np.mean(bgm ** 2)) + 1e-9)  # 배경음악은 대사보다 14 dB(기본) 작게
    mix = wetd[:, None] + bgm
    peak = np.abs(mix).max()
    if peak > 0.95:
        mix, dry, bgm = mix * 0.95 / peak, dry * 0.95 / peak, bgm * 0.95 / peak
    write(d / "scene.wav", mix, SR)
    write(d / "dialogue.wav", dry, SR)
    write(d / "bgm.wav", bgm, SR)
    held = {k: [str(c.relative_to(ROOT)) for c in clips[k][(12 if short else pos[k]):]] for k in cast}   # 장면에 안 쓴 녹음 = 채점 기준
    for k in cast:
        used.add(cast[k])
    (d / "truth.json").write_text(json.dumps({"speakers": cast, "turns": turns, "held": held,
                                              "source": "Zeroth-Korean (CC BY 4.0), 배경음악은 코드로 만듦"},
                                             ensure_ascii=False, indent=1))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "scene.wav"), "-filter_complex",
                    "[0:a]showwaves=s=1280x720:mode=cline:colors=0x8fa8ff:rate=25,format=yuv420p[v]",
                    "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-b:a", "192k",
                    str(d / "scene.mp4")], check=True)
    talk = {k: round(sum(x["end"] - x["start"] for x in turns if x["spk"] == k), 1) for k in cast}
    print(f"[scene] {name}: {end:.1f}초 · 차례 {len(turns)}번 · 사람마다 말한 시간 {talk} · 겹침 "
          f"{sum(1 for a, b in zip(turns, turns[1:]) if b['start'] < a['end'])}번", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "out" / "dub_scenes"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", help="이 장면만 (scene1_2p · scene2_3p · scene3_4p_fast · scene4_6p_bits)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sp = pick_speakers(rng)
    out = Path(a.out)
    used: set = set()
    want = lambda n: not a.only or a.only == n
    # 장면 1: 여자 · 남자 둘이 1분 (숏츠 한 편 정도)
    if want("scene1_2p"):
        build("scene1_2p", {"A": sp["F1"], "B": sp["M1"]}, "AB", 60, out, rng, used)
    # 장면 2: 여자 하나 · 남자 둘 (남자 둘은 목소리가 비슷해서 나누기 어려움), 75초, 차례가 고르지 않음
    if want("scene2_3p"):
        build("scene2_3p", {"A": sp["F2"], "B": sp["M1"], "C": sp["M2"]}, "ABACBCAB", 75, out, rng, used)
    # 장면 3: 넷(여자 둘 · 남자 둘)이 1~3.5초씩 빠르게 주고받음, 쉼 0.05~0.4초, 겹침 잦음 (진짜 드라마에 더 가까움)
    if want("scene3_4p_fast"):
        build("scene3_4p_fast", {"A": sp["F1"], "B": sp["F2"], "C": sp["M1"], "D": sp["M2"]}, "random", 60, out,
              np.random.default_rng(a.seed + 3), used, short=True)
    # 장면 4: 여섯 명 (주연 둘 · 조연 둘 · 단역 둘), 처음 듣는 목소리들, 배경음악 크게(대사보다 9 dB 작게), 약 2분.
    #   단역 E 는 한 번(말토막 하나, 4초 미만), F 는 두 번만 말함 → '말이 적은 사람'을 따로 잡는지 봄
    if want("scene4_6p_bits"):
        order = "ABABCABADBACBAEBABDCABADBCABFABDABCBADABCBFADABCAB"
        build("scene4_6p_bits", {"A": sp["F3"], "B": sp["M3"], "C": sp["F4"], "D": sp["M4"], "E": sp["F5"], "F": sp["M5"]},
              order, 200, out, np.random.default_rng(a.seed + 4), used, short=True, bgm_db=-9.0, once=True, bits="EF")


if __name__ == "__main__":
    main()
