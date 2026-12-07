"""교수님 라이브 데모 점검: 처음 보는 사람이 1분 녹음 → 앱과 똑같이 맞추기 → 그 목소리로 영어 (12-06, Pod GPU, 사람마다 약 1분).

  python scripts/demo_check.py --out /root/demo_check
  python scripts/demo_check.py --spk zeroth_105,ears_p021 --out /root/demo_check

왜: 발표 PPT 의 핵심 = '1분만 녹음하면 내 목소리로 영어'. 데모 전에 학습·설정 고르기에 한 번도 안 쓴 목소리로 확인.
사람: 시험대(ref_tune_exp.PANEL) 한국어 10명 (Zeroth test — 기본 모델·설정 고르기에 안 씀) + 나이 든 영어 2명 (EARS)
앱과 같게 (app.live, pipeline.vc_train.enroll):
  1분 녹음 = 그 사람 평온 낭독 앞쪽 60초 (앱의 목소리 만들기 4문장 ≈ 1분과 같은 양). 크기 맞춤(voice_learn.normalize)
  참조 = 그중 앞쪽 REF_DEMO_S 초 (앱은 평온 녹음 한 개만 참조로 씀: 라니 22.3초)
  맞추기 = pipeline.ref_tune.tune (목표 = 1분 녹음 ECAPA 평균) — 앱의 '목소리 맞추는 중' 그대로
  실시간 설정 = app.live.new_vc 기본값 (0.24초 · 반복 15 · 말 시작 터짐 막기 0 dB)
소리: 실제 동시통역 Gemini 영어 T1_000~002 (맞추기 연습 문장 T1_005~009 와 안 겹침)
진짜 목소리 = 1분 녹음에 안 들어간 다른 녹음 (10초)
잼: 변환 영어 vs 그 사람의 1분 밖 녹음(최대 60초) ECAPA·WavLM 코사인×100 — 맞추기 전/후
    기준: 같은 사람 녹음끼리 WavLM 약 97 · 남의 목소리 약 71~76 (12-05 시험대)
결과: <out>/<사람>/{real,before,en}.wav + <out>/results.json (공개 자료 목소리, git 에 안 올림)
  before.wav = 맞추기 전 영어 (참조만 보여 주고 바로 흉내) · en.wav = 맞춘 뒤 영어
  --before-only: 맞추기 전 영어만 다시 만듦 (12-06 처음 돌릴 땐 안 남겼음, results.json·en.wav 는 그대로)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import ref_tune_exp as R  # noqa: E402

KO = [f"zeroth_{i}" for i in (104, 105, 112, 118, 121, 126, 132, 137, 147, 149)]
OLD = ["ears_p065", "ears_p021"]
REF_DEMO_S = 22.0
SRC = sorted((ROOT / "out" / "s2st" / "gemini_live").glob("T1_*.wav"))[:3]


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def convert_only(vc, srcs):
    """영어 3문장을 실시간처럼 0.1초씩 밀어 넣어 변환 (같은 무작위값 → 맞추기 전/후가 같은 조건)."""
    import torch
    parts = []
    for ys_, s in srcs:
        torch.manual_seed(0)
        vc.reset()
        o = np.concatenate([vc.push(ys_[i:i + s // 10], s) for i in range(0, len(ys_), s // 10)] + [vc.flush()])
        parts += [librosa.effects.trim(o, top_db=40)[0], np.zeros(int(0.6 * vc.sr), np.float32)]
    return np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spk", default=",".join(KO + OLD))
    ap.add_argument("--out", required=True)
    ap.add_argument("--before-only", action="store_true")
    ap.add_argument("--iters", type=int, default=120, help="맞추기 횟수 (앱 기본 120, 12-07 빠르게 해 보기)")
    a = ap.parse_args()
    import torch
    from app.live import REF_MAX_S
    from pipeline import ref_tune
    from pipeline import voice_learn as VL
    from pipeline.speaker_verify import emb_ecapa, emb_wavlm
    from pipeline.vc_stream import StreamVC, VCParams
    from pipeline.vc_train import _base

    out = Path(a.out)
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=float(REF_MAX_S), extra_time=2.0,
                 out_gain=0.7, env_cap_db=0.0)
    ck, cfg = _base()
    srcs = [sf.read(s, dtype="float32") for s in SRC]
    shared, res = None, {}
    for spk in a.spk.split(","):
        t0 = time.time()
        d = out / spk
        d.mkdir(parents=True, exist_ok=True)
        enroll, held, tot = R.split_clips(R.spk_dir(spk))
        # 1분 녹음: 앱이 받을 때처럼 품질 검사 + 크기 맞춤 (16 kHz 저장은 앱과 달리 22 kHz 그대로 — 참조 음질 유지)
        en_clips = []
        for i, c in enumerate(enroll):
            y, sr = librosa.load(c, sr=22050)
            if VL.enroll_problem(y, sr):
                continue
            f = work / f"{spk}_{i:02d}.wav"
            sf.write(f, VL.normalize(y, sr), sr)
            en_clips.append(f)
        ys, acc = [], 0.0
        for f in en_clips:
            y, _ = librosa.effects.trim(librosa.load(f, sr=22050)[0], top_db=35)
            ys += [y, np.zeros(int(0.15 * 22050), np.float32)]
            acc += len(y) / 22050
            if acc >= REF_DEMO_S:
                break
        ref = work / f"{spk}_ref.wav"
        sf.write(ref, np.concatenate(ys)[: int(REF_DEMO_S * 22050)], 22050)
        y16 = [librosa.load(f, sr=16000)[0] for f in en_clips]
        target = unit(np.mean([unit(emb_ecapa(y)) for y in y16], 0))
        if a.before_only:
            vc = StreamVC(ck, cfg, str(ref), params=p, models=shared)
            if shared is None:
                shared = (vc.model, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
            sf.write(d / "before.wav", convert_only(vc, srcs), vc.sr)
            print(f"[demo] {spk:10s} 맞추기 전 영어 저장", flush=True)
            del vc
            torch.cuda.empty_cache()
            continue
        # 채점 목표: 1분 밖 녹음 최대 60초
        hc, ht = [], 0.0
        for c in held:
            y = librosa.load(c, sr=16000)[0]
            hc.append(y)
            ht += len(y) / 16000
            if ht >= 60:
                break
        cent = {"ecapa": unit(np.mean([unit(emb_ecapa(y)) for y in hc], 0)),
                "wavlm": unit(np.mean([unit(emb_wavlm(y)) for y in hc], 0))}
        y, sr = librosa.load(held[0], sr=22050)
        real = librosa.effects.trim(y, top_db=35)[0][: 10 * sr]
        sf.write(d / "real.wav", real, sr)
        f0 = librosa.yin(librosa.resample(real, orig_sr=sr, target_sr=16000), fmin=60, fmax=400, sr=16000)

        def convert(vc):
            w = convert_only(vc, srcs)
            w16 = librosa.resample(w, orig_sr=vc.sr, target_sr=16000)
            return w, {"ecapa": round(float(unit(emb_ecapa(w16)) @ cent["ecapa"]) * 100, 1),
                       "wavlm": round(float(unit(emb_wavlm(w16)) @ cent["wavlm"]) * 100, 1)}

        vc = StreamVC(ck, cfg, str(ref), params=p, models=shared)
        if shared is None:
            shared = (vc.model, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
        wb, before = convert(vc)
        sf.write(d / "before.wav", wb, vc.sr)
        t1 = time.time()
        info = ref_tune.tune(vc, target, iters=a.iters, log=lambda s: None)
        tune_s = time.time() - t1
        w, after = convert(vc)
        sf.write(d / "en.wav", w, vc.sr)
        res[spk] = {"desc": R.PANEL.get(spk, ""), "pitch_hz": round(float(np.median(f0)), 0),
                    "enroll_s": round(sum(len(y) / 16000 for y in y16), 1), "ref_s": round(min(acc, REF_DEMO_S), 1),
                    "before": before, "after": after, "tune_s": round(tune_s, 1), "tune_info": info,
                    "took_s": round(time.time() - t0, 1)}
        print(f"[demo] {spk:10s} {res[spk]['desc']:14s} 높이 {res[spk]['pitch_hz']:.0f} Hz · 1분 녹음 {res[spk]['enroll_s']}초"
              f" · 맞추기 {tune_s:.0f}초 · WavLM {before['wavlm']} → {after['wavlm']} · ECAPA {before['ecapa']} → {after['ecapa']}",
              flush=True)
        del vc
        torch.cuda.empty_cache()
    if a.before_only:
        shutil.rmtree(work, ignore_errors=True)
        return
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    w = [r["after"]["wavlm"] for r in res.values()]
    print(f"[demo] 끝: {len(res)}명 · 맞춘 뒤 WavLM 평균 {np.mean(w):.1f} (같은 사람 약 97 · 남 약 71~76)", flush=True)


if __name__ == "__main__":
    main()
