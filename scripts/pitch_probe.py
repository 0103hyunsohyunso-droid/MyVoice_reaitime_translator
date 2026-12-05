"""변환 목소리 높이가 어디서 정해지나: 원본(Gemini 영어) 높이를 바꾸면 변환 결과 높이도 따라가나 (Pod, GPU, 약 2분).

  python scripts/pitch_probe.py --profile 라니

배경 (12-05): 엄마(라니) 평온 녹음 높이 중앙값 139 Hz, 동시통역 변환 결과는 120~124 Hz (약 2~3반음 낮음)
  → 사용자가 "엄마보다 두꺼운 목소리"라고 들음. 밝기(스펙트럼 중심)는 오히려 변환 쪽이 높음 → 마이크 탓은 아님.
시험: 같은 영어 2문장의 높이를 −7·−4·0·+3·+6 반음 옮긴 뒤 지금 앱 설정(등록 녹음 참조 + 참조 조절)으로 변환
  → 결과 높이(중앙 Hz)와 닮은 정도(ECAPA·WavLM, 평온 녹음 대비 코사인×100)
결과: logs/pitch_probe.json · 듣기용 out/pitch_probe/<이름>/ (*.wav 는 git 에 안 올라감, 다 들으면 지울 것)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import profile as prof  # noqa: E402
from pipeline.speaker_verify import emb_ecapa, emb_wavlm, wav16  # noqa: E402

SRC = sorted((ROOT / "out" / "s2st" / "gemini_live").glob("T1_*.wav"))[:2]
SHIFTS = (-7, -4, 0, 3, 6)


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def f0_med(y, sr):
    y, _ = librosa.effects.trim(y, top_db=35)
    f0, vf, _ = librosa.pyin(y, fmin=60, fmax=600, sr=sr, frame_length=2048)
    g = f0[vf & ~np.isnan(f0)]
    return float(np.median(g)) if len(g) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    a = ap.parse_args()
    from app.live import _profile_ref
    from pipeline import ref_tune
    from pipeline.vc_stream import StreamVC, VCParams
    from pipeline.vc_train import _base

    name = a.profile
    d = prof.profile_dir(name)
    neu = sorted((d / "clips").glob("neutral_*.wav"))
    ys = [librosa.load(c, sr=16000)[0] for c in neu]
    cent = (unit(np.mean([unit(emb_ecapa(wav16(y, 16000))) for y in ys], 0)),
            unit(np.mean([unit(emb_wavlm(wav16(y, 16000))) for y in ys], 0)))
    real_f0 = float(np.median([f0_med(*librosa.load(c, sr=22050)) for c in neu]))
    ck, cfg = _base()
    ref = _profile_ref(name)
    vc = StreamVC(ck, cfg, ref, params=VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=25,
                                                extra_time=2.0, out_gain=0.7))
    tune = d / "tune_enroll.pt"
    tuned = tune.exists() and ref_tune.load(vc, tune, ref)
    out_dir = ROOT / "out" / "pitch_probe" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"[pitch] '{name}' 진짜 평온 녹음 높이 {real_f0:.0f} Hz · 참조 조절 {'씀' if tuned else '없음'}", flush=True)
    for st in SHIFTS:
        src_f0, out_f0, ec, wl = [], [], [], []
        for i, s in enumerate(SRC):
            y, sr = sf.read(s, dtype="float32")
            if st:
                y = librosa.effects.pitch_shift(y, sr=sr, n_steps=st)
            src_f0.append(f0_med(y, sr))
            torch.manual_seed(0)
            vc.reset()
            o = np.concatenate([vc.push(y[j:j + sr // 10], sr) for j in range(0, len(y), sr // 10)] + [vc.flush()])
            out_f0.append(f0_med(o, vc.sr))
            o16 = wav16(o, vc.sr)
            ec.append(float(unit(emb_ecapa(o16)) @ cent[0]))
            wl.append(float(unit(emb_wavlm(o16)) @ cent[1]))
            if i == 0:
                sf.write(out_dir / f"원본{st:+d}반음.wav", o, vc.sr)
        r = {"shift": st, "src_hz": round(float(np.median(src_f0))), "out_hz": round(float(np.median(out_f0))),
             "gap_semitones": round(12 * np.log2(np.median(out_f0) / real_f0), 1),
             "ecapa": round(float(np.mean(ec)) * 100, 1), "wavlm": round(float(np.mean(wl)) * 100, 1)}
        rows.append(r)
        print(f"[pitch] 원본 {st:+d}반음: 원본 {r['src_hz']} Hz → 결과 {r['out_hz']} Hz "
              f"(진짜보다 {r['gap_semitones']:+.1f}반음) · ECAPA {r['ecapa']} · WavLM {r['wavlm']}", flush=True)
    log = ROOT / "logs" / "pitch_probe.json"
    log.write_text(json.dumps({"profile": name, "real_hz": round(real_f0), "tuned": tuned, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
