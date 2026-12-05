"""파라미터 조절 가능성 확인: Seed-VC 의 '목소리 지문'(style, 숫자 192개)이 목소리를 얼마나 정하나 (Pod, GPU, 약 10분).

  python scripts/param_probe.py

Seed-VC 가 목소리를 정하는 세 가지
  style   : CAMPPlus 목소리 지문 192개 (DiT 에 토큰 하나로 들어감)  ← 조절 손잡이 후보
  mel_ref : 참조 소리의 스펙트럼 (DiT 가 '이어서 말하기'로 흉내 냄)
  prompt  : 참조 소리의 말 내용

시험: 은행(Zeroth) 6명. 참조 소리는 A 그대로 두고 지문만 B 로 바꿔서 같은 영어 3문장을 변환
  당김 = (지문만 바꾼 결과가 B 에 가까워진 정도) / (B 를 통째로 쓴 결과가 B 에 가까운 정도)
    0% 면 지문은 거의 안 쓰임 (참조 소리가 다 정함), 100% 면 지문만으로 목소리가 B 가 됨
  섞기: style = A + α(B − A), α = 0 · 0.5 · 1 · 2  (손잡이처럼 연속으로 움직이는지)
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.speaker_verify import emb_ecapa  # noqa: E402
from pipeline.vc_stream import StreamVC, VCParams  # noqa: E402

SEEDVC = Path(os.getenv("SEEDVC_DIR", "/workspace/seed-vc"))
BANK = ROOT / "data" / "bank" / "zeroth"
SRC = sorted((ROOT / "out" / "s2st" / "gemini_live").glob("T1_*.wav"))[:3]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def make_ref(clips, out, sec=10.0):
    ys, tot = [], 0.0
    for c in clips:
        y, _ = librosa.load(c, sr=22050)
        y, _ = librosa.effects.trim(y, top_db=35)
        ys += [y, np.zeros(int(0.15 * 22050), np.float32)]
        tot += len(y) / 22050
        if tot >= sec:
            break
    sf.write(out, np.concatenate(ys)[: int(sec * 22050)], 22050)
    return str(out)


def convert(vc, y, sr):
    torch.manual_seed(0)
    vc.reset()
    return np.concatenate([vc.push(y[i:i + sr // 10], sr) for i in range(0, len(y), sr // 10)] + [vc.flush()])


def main():
    ck = str(next((SEEDVC / "checkpoints" / "models--Plachta--Seed-VC" / "snapshots").glob("*/DiT_uvit_tat_xlsr_ema.pth")))
    cfg = str(SEEDVC / "configs" / "presets" / "config_dit_mel_seed_uvit_xlsr_tiny.yml")
    spks = sorted(p for p in BANK.iterdir() if p.is_dir() and len(list(p.glob("*.wav"))) >= 40)
    rng = np.random.default_rng(0)
    pick = [spks[i] for i in rng.choice(len(spks), 6, replace=False)]
    p = VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=25, extra_time=2.0, out_gain=0.7)
    srcs = [sf.read(s, dtype="float32") for s in SRC]
    cond, cent = {}, {}
    vc = None
    for sp in pick:
        cs = sorted(sp.glob("*.wav"))
        ref = make_ref(cs[:10], Path("/tmp") / f"probe_ref_{sp.name}.wav")
        if vc is None:
            vc = StreamVC(ck, cfg, ref, params=p)
        else:
            vc.set_reference(ref)
        cond[sp.name] = (vc.style.clone(), vc.mel_ref.clone(), vc.prompt.clone())
        cent[sp.name] = unit(np.mean([emb_ecapa(librosa.load(c, sr=16000)[0]) for c in cs[10:30]], 0))
    names = [sp.name for sp in pick]

    def run(style, mel, prompt):
        vc.style, vc.mel_ref, vc.prompt = style, mel, prompt
        es = [unit(emb_ecapa(librosa.resample(convert(vc, y, sr), orig_sr=vc.sr, target_sr=16000))) for y, sr in srcs]
        return unit(np.mean(es, 0))

    full = {n: run(*cond[n]) for n in names}
    print("[probe] 통째로 쓴 결과가 본인에 가까운 정도 (코사인): " +
          " · ".join(f"{n[-3:]} {float(full[n] @ cent[n]):.3f}" for n in names), flush=True)
    pulls, mel_pulls, rows = [], [], []
    for a, b in itertools.permutations(names, 2):
        sa, ma, pa = cond[a]
        sb, mb, pb = cond[b]
        base = float(full[a] @ cent[b])                # A 그대로일 때 B 와의 코사인
        top = float(full[b] @ cent[b])                 # B 통째로
        e_style = run(sb, ma, pa)                      # 참조는 A, 지문만 B
        e_mel = run(sa, mb, pb)                        # 참조는 B, 지문만 A
        pull = (float(e_style @ cent[b]) - base) / max(top - base, 1e-6)
        mpull = (float(e_mel @ cent[b]) - base) / max(top - base, 1e-6)
        pulls.append(pull)
        mel_pulls.append(mpull)
        rows.append({"a": a, "b": b, "style_pull": round(pull, 3), "ref_pull": round(mpull, 3)})
    print(f"[probe] 지문만 B 로: B 쪽으로 당김 중앙값 {np.median(pulls) * 100:.0f}% (범위 {np.min(pulls) * 100:.0f}~{np.max(pulls) * 100:.0f}%)", flush=True)
    print(f"[probe] 참조 소리만 B 로: B 쪽으로 당김 중앙값 {np.median(mel_pulls) * 100:.0f}% (범위 {np.min(mel_pulls) * 100:.0f}~{np.max(mel_pulls) * 100:.0f}%)", flush=True)
    mix = []
    for a, b in list(itertools.permutations(names, 2))[:6]:
        sa, ma, pa = cond[a]
        sb = cond[b][0]
        line = []
        for al in (0.0, 0.5, 1.0, 2.0):
            e = run(sa + al * (sb - sa), ma, pa)
            line.append(round(float(e @ cent[b]) - float(e @ cent[a]), 3))
        mix.append(line)
        print(f"[probe] 섞기 {a[-3:]}→{b[-3:]} α=0·0.5·1·2: (B 코사인 − A 코사인) {line}", flush=True)
    (ROOT / "logs" / "param_probe.json").write_text(json.dumps({"pairs": rows, "mix": mix}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
