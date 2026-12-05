"""말 시작 '팍' 터짐 확인 + 고친 뒤 비교 (Pod, GPU, 약 3분).

  python scripts/onset_check.py --profile 라니 --ko-src 이현서

배경 (12-06): 사용자가 "말할 때마다 처음 낱말이 팍팍 터지듯 나온다"고 들음. 재 보니 무음 뒤 첫 0.24초 조각이
  원본보다 10~18 dB 크게 만들어짐 (그 뒤로는 원본 크기를 따라감). VCParams.env_cap_db 로 원본 크기를 넘지 않게 줄여 본다.
소리
  영어: out/s2st/gemini_live/T1_000~004 (실제 동시통역 Gemini 영어)
  한국어: --ko-src 프로필의 평온 등록 녹음 (그 사람 목소리 → 이 사람 목소리). 등록 대본이 같아서 진짜 녹음과 같은 글로 비교 가능
설정: 앱이 이 사람에게 쓰는 그대로 (app.live._voice: 참조 + 참조 조절)
잼
  말 시작 튐 = 원본 말 시작마다 첫 0.3초 동안 (변환 크기 − 원본 크기) 가 평소 차이보다 큰 정도 (dB). 0 에 가까울수록 좋음
  쨍함 = 원본 말 시작마다 첫 0.2초 동안 (변환 고음 비율 − 원본 고음 비율) 이 평소 차이보다 큰 정도 (dB). 0 에 가까울수록 좋음
  닮은 정도 = 진짜 평온 녹음과 ECAPA·WavLM 코사인×100 (고쳐도 목소리가 안 바뀌는지)
결과: logs/onset_check.json · 듣기용 out/onset_check/<이름>/ (*.wav 는 git 에 안 올라감, 다 들으면 지울 것)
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

VARIANTS = {"지금": {}, "고침": {"env_cap_db": 0.0},
            "고침+전체6dB": {"env_cap_db": 0.0, "env_body_cap_db": 6.0}}


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def env(y, sr):
    h = int(0.025 * sr)
    n = len(y) // h
    return 20 * np.log10(np.sqrt((y[: n * h].reshape(n, h) ** 2).mean(1)) + 1e-9)


def onset_excess(out, osr, src, ssr, lag_s):
    """원본 말 시작(0.25초 이상 무음 뒤)마다, 처음 0.3초 동안 '변환 크기 − 원본 크기'가 평소 차이보다 얼마나 큰지 (dB, 최대값) 평균.
    0 에 가까울수록 원본처럼 시작함. 변환 출력은 원본보다 lag_s 초 늦음 (구조적 지연, StreamVC 버퍼 크기로 계산)."""
    eo, es = env(out, osr), env(src, ssr)
    lag = int(round(lag_s / 0.025))
    m = min(len(es), len(eo) - lag)
    d = eo[lag:lag + m] - es[:m]
    speech = es[:m] > es.max() - 30
    off = np.median(d[speech])
    ex, quiet = [], 10
    for i in range(m):
        if speech[i] and quiet >= 10:
            w = slice(i, min(m, i + 12))
            ex.append(float((d[w] - off)[speech[w]].max()))
        quiet = 0 if speech[i] else quiet + 1
    return float(np.mean(ex)) if ex else float("nan")


def hf_share(y, sr):
    """20 ms 칸마다 (4 kHz 위 에너지 / 전체) dB. 높을수록 쨍하고 치찰음이 많음."""
    y = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=441, center=False)) ** 2
    f = librosa.fft_frequencies(sr=22050, n_fft=1024)
    tot = S.sum(0) + 1e-12
    return 10 * np.log10(tot + 1e-12), 10 * np.log10(S[f > 4000].sum(0) / tot + 1e-12)


def onset_hf(out, osr, src, ssr, lag_s):
    """원본 말 시작마다 처음 0.2초 동안 '변환 고음 비율 − 원본 고음 비율'이 평소보다 얼마나 큰지 (dB, 평균) 평균. 0 이 좋음."""
    lo, ho = hf_share(out, osr)
    ls, hs = hf_share(src, ssr)
    lag = int(round(lag_s / 0.02))
    m = min(len(ls), len(lo) - lag)
    d = ho[lag:lag + m] - hs[:m]
    sp = ls[:m] > ls[:m].max() - 35
    off = np.median(d[sp])
    ex, q = [], 12
    for i in range(m):
        if sp[i] and q >= 12:
            w = slice(i, min(m, i + 10))
            ex.append(float(np.mean((d[w] - off)[sp[w]])))
        q = 0 if sp[i] else q + 1
    return float(np.mean(ex)) if ex else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--ko-src", required=True)
    a = ap.parse_args()
    from app.live import _voice
    from pipeline import ref_tune
    from pipeline.vc_stream import StreamVC, VCParams

    srcs = [(f"영어{i + 1}", *sf.read(s, dtype="float32"))
            for i, s in enumerate(sorted((ROOT / "out" / "s2st" / "gemini_live").glob("T1_*.wav"))[:5])]
    ko = sorted((prof.profile_dir(a.ko_src) / "clips").glob("neutral_*.wav"))[0]
    srcs.append(("한국어", librosa.load(ko, sr=24000)[0], 24000))
    neu = sorted((prof.profile_dir(a.profile) / "clips").glob("neutral_*.wav"))
    ys = [librosa.load(c, sr=16000)[0] for c in neu]
    cent = (unit(np.mean([unit(emb_ecapa(wav16(y, 16000))) for y in ys], 0)),
            unit(np.mean([unit(emb_wavlm(wav16(y, 16000))) for y in ys], 0)))
    out_dir = ROOT / "out" / "onset_check" / a.profile
    out_dir.mkdir(parents=True, exist_ok=True)
    y, sr = librosa.load(neu[0], sr=None)
    sf.write(out_dir / "0_진짜_평온녹음_전체.wav", y, sr)
    y, sr = librosa.load(ko, sr=None)
    sf.write(out_dir / "0_한국어_원본.wav", y, sr)

    ck, cfg, ref, kind, tune = _voice(a.profile)
    res = {"profile": a.profile, "kind": kind, "source": {}, "variants": {}}
    vc = None
    for vname, kw in VARIANTS.items():
        cap = kw.get("env_cap_db")
        p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=25, extra_time=2.0, out_gain=0.7, **kw)
        if vc is None:
            vc = StreamVC(ck, cfg, ref, params=p)
            tuned = bool(tune) and ref_tune.load(vc, tune, ref)
        else:
            vc.p = p
        row = {"jump": {}, "hf": {}, "capped_frames": 0}
        ec, wl = [], []
        for name, y, sr in srcs:
            torch.manual_seed(0)
            vc.reset()
            o = np.concatenate([vc.push(y[j:j + sr // 10], sr) for j in range(0, len(y), sr // 10)] + [vc.flush()])
            lag_s = ((vc.ret_len + vc.skip_tail) * vc.zc - vc.block) / vc.sr
            row["jump"][name] = round(onset_excess(o, vc.sr, y, sr, lag_s), 1)
            row["hf"][name] = round(onset_hf(o, vc.sr, y, sr, lag_s), 1)
            row["lag_s"] = round(lag_s, 3)
            row.setdefault("ms", []).extend(vc.proc_ms[3:])
            row["capped_frames"] += vc.n_capped
            if cap is not None and len(vc.env_body) >= 25:
                row.setdefault("ratio_db", []).append(round(20 * float(np.log10(np.median(vc.env_body))), 1))
            o16 = wav16(o, vc.sr)
            ec.append(float(unit(emb_ecapa(o16)) @ cent[0]))
            wl.append(float(unit(emb_wavlm(o16)) @ cent[1]))
            sf.write(out_dir / f"{name}_{vname.replace(' ', '')}.wav", o, vc.sr)
        row["ecapa"] = round(float(np.mean(ec)) * 100, 1)
        row["ms_p90"] = round(float(np.percentile(row.pop("ms"), 90)))
        row["wavlm"] = round(float(np.mean(wl)) * 100, 1)
        res["variants"][vname] = row
        print(f"[onset] {vname:8s} 말 시작이 원본보다 더 큰 정도(dB): " + " · ".join(f"{k} {v:+.1f}" for k, v in row["jump"].items())
              + "\n         쨍함(고음, dB): " + " · ".join(f"{k} {v:+.1f}" for k, v in row["hf"].items())
              + f"\n         줄인 칸 {row['capped_frames']} | 지연 {row['lag_s']}초"
              + f" | 출력/원본 비 dB {row.get('ratio_db')} | 계산 90% {row['ms_p90']} ms | ECAPA {row['ecapa']} · WavLM {row['wavlm']}", flush=True)
    print(f"[onset] 설정: {kind} · 참조 조절 {'적용' if tuned else '없음'}", flush=True)
    (ROOT / "logs" / "onset_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
