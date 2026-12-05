"""앱이 지금 그 사람에게 쓰는 목소리 설정 그대로 영어 문장 몇 개를 만들어 들어 보기 (Pod, GPU, 약 1분).

  python scripts/voice_samples.py --profile 라니 [--n 5]

설정은 app.live._voice(profile) 를 그대로 쓴다 (모은 목소리로 고른 voice.json > 등록 녹음 참조 조절 tune_enroll.pt > 조절 없음).
소리 = out/s2st/gemini_live/T1_*.wav (실제 동시통역 Gemini 영어) 를 0.1초씩 넣는 실시간 방식으로 변환.
결과: out/voice_samples/<이름>/  (*.wav 는 git 에 안 올라감 · 목소리는 생체 정보라 다 들으면 지울 것)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    from app.live import _voice
    from pipeline import ref_tune
    from pipeline.vc_stream import StreamVC, VCParams

    ck, cfg, ref, kind, tune = _voice(a.profile)
    vc = StreamVC(ck, cfg, ref, params=VCParams(block_time=0.24, diffusion_steps=15, max_prompt_length=25,
                                                extra_time=2.0, out_gain=0.7))
    tuned = bool(tune) and ref_tune.load(vc, tune, ref)
    src_dir = ROOT / "out" / "s2st" / "gemini_live"
    texts = json.loads((src_dir / "timings.json").read_text(encoding="utf-8"))
    out = ROOT / "out" / "voice_samples" / a.profile
    out.mkdir(parents=True, exist_ok=True)
    print(f"[samples] '{a.profile}' 설정: {kind} · 참조 조절 {'적용' if tuned else '없음'}", flush=True)
    for i, s in enumerate(sorted(src_dir.glob("T1_*.wav"))[: a.n]):
        y, sr = sf.read(s, dtype="float32")
        torch.manual_seed(0)
        vc.reset()
        o = np.concatenate([vc.push(y[j:j + sr // 10], sr) for j in range(0, len(y), sr // 10)] + [vc.flush()])
        sf.write(out / f"{i + 1}.wav", o, vc.sr)
        print(f"[samples] {i + 1}. {texts[s.stem]['text_out']}", flush=True)


if __name__ == "__main__":
    main()
