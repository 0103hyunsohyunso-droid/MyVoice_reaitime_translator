"""평문 vs 감정: 새 사용자 목소리가 어느 방식에서 덜 닮는지 잰다 (Pod, GPU, 한 사람당 약 5분).

  python scripts/plain_check.py --profile 라니 --profile test1

같은 영어 5문장(out/s2st/gemini_live T1_000~004, 동시통역 실측 출력)을 방식마다 만들어서
그 사람의 평온 녹음(평소 말하는 목소리)과 얼마나 닮았는지 잰다.
  문장 단위 (감정 넣는 옛 방식, XTTS): 평온 지문으로 / 기쁨 지문으로 / 화남 지문으로
  동시통역 (Gemini 소리 → 내 목소리 변환, Seed-VC):
    조절 없음 / 조절 목표 = 등록 녹음 4개 전부 (지금 앱) / 조절 목표 = 평온 녹음만 (평문)
판정기 두 개 (코사인×100, 높을수록 닮음)
  ECAPA: 참조 조절이 직접 맞추는 기준이라 조절 쪽에 유리할 수 있음
  WavLM: 조절에 안 쓴 다른 판정기 → 이쪽을 더 믿는다
기준선: 그 사람 감정 녹음 ↔ 평온 녹음 (같은 사람) · 은행(Zeroth) 남 5명 실제 녹음 ↔ 평온 녹음 (남)
듣기용: out/plain_check/<이름>/  (*.wav 는 git 에 안 올라감 · 목소리는 생체 정보라 다 들으면 지울 것)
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
from pipeline import voice_learn as VL  # noqa: E402
from pipeline.speaker_verify import emb_ecapa, emb_wavlm, wav16  # noqa: E402

SRC = ROOT / "out" / "s2st" / "gemini_live"
N = 5


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def embs(y, sr):
    y16 = wav16(y, sr)
    return unit(emb_ecapa(y16)), unit(emb_wavlm(y16))


def good_clips(name):
    cs = sorted((prof.profile_dir(name) / "clips").glob("*.wav"))
    return [c for c in cs if not VL.enroll_problem(*librosa.load(c, sr=None))]


def score(outs, cent):
    """outs = [(y, sr)] → {"ecapa": 평균 코사인×100, "wavlm": ...}"""
    es = [embs(y, sr) for y, sr in outs]
    return {"ecapa": round(float(np.mean([e @ cent[0] for e, _ in es])) * 100, 1),
            "wavlm": round(float(np.mean([w @ cent[1] for _, w in es])) * 100, 1)}


def run(name, texts, srcs, out_dir):
    from app.live import _profile_ref
    from pipeline.vc_train import _base, _centroid
    from pipeline.vc_stream import StreamVC, VCParams, load_dit
    from pipeline import ref_tune, tts

    d = prof.profile_dir(name)
    clips = good_clips(name)
    neu = [c for c in clips if c.stem.startswith("neutral_")]
    emo = [c for c in clips if not c.stem.startswith("neutral_")]
    if not neu:
        raise SystemExit(f"'{name}' 평온 녹음이 없어요")
    ne = [embs(*librosa.load(c, sr=16000)) for c in neu]
    cent = (unit(np.mean([e for e, _ in ne], 0)), unit(np.mean([w for _, w in ne], 0)))
    res = {"profile": name, "clips": [c.name for c in clips], "rows": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    y, sr = librosa.load(neu[0], sr=None)
    sf.write(out_dir / "0_진짜_평온녹음.wav", y[: int(8 * sr)], sr)

    # 기준선
    if emo:
        res["rows"]["기준: 같은 사람 감정 녹음"] = score([librosa.load(c, sr=16000) for c in emo], cent)
    bank = sorted((ROOT / "data" / "bank" / "zeroth").glob("zeroth_*"))[:5]
    if bank:
        res["rows"]["기준: 남 5명 실제 녹음"] = score(
            [librosa.load(sorted(b.glob("*.wav"))[0], sr=16000) for b in bank], cent)
    res["rows"]["기준: 변환 전 Gemini 영어"] = score([sf.read(s, dtype="float32") for s in srcs], cent)

    # 문장 단위 (XTTS)
    spk = np.load(d / "speaker_embedding.npy")
    for e in ("neutral", "happy", "angry"):
        lat = d / f"gpt_latent_{e}.npy"
        if not lat.exists():
            continue
        outs = []
        for i, t in enumerate(texts):
            torch.manual_seed(0)
            w = tts.synthesize(t, np.load(lat), spk)
            outs.append((w, 24000))
            if i < 2:
                sf.write(out_dir / f"1_문장단위_{e}_{i}.wav", w, 24000)
        res["rows"][f"문장 단위 (XTTS · {e} 지문)"] = score(outs, cent)
        print(f"[plain] {name} 문장 단위 {e}: {res['rows'][f'문장 단위 (XTTS · {e} 지문)']}", flush=True)
    del tts._model
    tts._model = None
    torch.cuda.empty_cache()
    torch.set_grad_enabled(True)          # tts.load() 가 기울기 계산을 통째로 꺼 둠 → 참조 조절(기울기 필요)이 실패함

    # 동시통역 (Seed-VC)
    ck, cfg = _base()
    ref = _profile_ref(name)
    p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=25, extra_time=2.0, out_gain=0.7)
    cands = [("조절 없음", None), ("조절 목표 = 녹음 4개 전부 (지금)", _centroid(clips)),
             ("조절 목표 = 평온 녹음만 (평문)", _centroid(neu))]
    shared = None
    for k, (label, target) in enumerate(cands):
        models = None if shared is None else (load_dit(ck, cfg, shared[0]), *shared[1:])
        vc = StreamVC(ck, cfg, ref, params=p, models=models)
        if shared is None:
            shared = (vc.device, vc.semantic_fn, vc.vocoder, vc.campplus, vc.to_mel, vc.mel_args)
        if target is not None:
            torch.manual_seed(0)
            ref_tune.tune(vc, target)
            torch.cuda.empty_cache()
        outs = []
        for i, s in enumerate(srcs):
            torch.manual_seed(0)
            y, sr = sf.read(s, dtype="float32")
            vc.reset()
            o = np.concatenate([vc.push(y[j:j + sr // 10], sr) for j in range(0, len(y), sr // 10)] + [vc.flush()])
            outs.append((o, vc.sr))
            if i < 2:
                sf.write(out_dir / f"2_동시통역_{k}_{label.split(' (')[0].replace(' ', '').replace('=', '_')}_{i}.wav", o, vc.sr)
        res["rows"][f"동시통역 · {label}"] = score(outs, cent)
        print(f"[plain] {name} 동시통역 {label}: {res['rows'][f'동시통역 · {label}']}", flush=True)
        del vc
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="append", required=True)
    a = ap.parse_args()
    tim = json.loads((SRC / "timings.json").read_text(encoding="utf-8"))
    srcs = sorted(SRC.glob("T1_*.wav"))[:N]
    texts = [tim[s.stem]["text_out"] for s in srcs]
    allres = []
    for name in a.profile:
        r = run(name, texts, srcs, ROOT / "out" / "plain_check" / name)
        allres.append(r)
        print(f"\n[plain] === {name} (닮을 대상: 평온 녹음 · 코사인×100) ===", flush=True)
        for k, v in r["rows"].items():
            print(f"[plain]   {k:34s} ECAPA {v['ecapa']:5.1f} · WavLM {v['wavlm']:5.1f}", flush=True)
    log = ROOT / "logs" / "plain_check.json"
    log.parent.mkdir(exist_ok=True)
    log.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
